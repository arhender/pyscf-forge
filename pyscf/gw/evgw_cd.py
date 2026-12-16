#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

'''
Spin-restricted eigenvalue self-consistent GW (evGW, evGW0) with canonical contour
deformation.

In every cycle n the quasiparticle equation

    e_p^(n+1) = e_p^MF + Sigma^x_pp - vxc_pp + Re Sigma^c_pp(e_p^(n+1); {e^(n)})

is solved (Newton) for the orbitals in gw.orbs.  The correlation self-energy is evaluated by
contour deformation (imaginary-axis Gauss-Legendre integral plus residues with one dielectric
matrix per residue), built from the previous spectrum {e^(n)} in the Green's function
(imaginary-axis kernel, residue positions) and, for evGW, in the response function of W;
evGW0 keeps W at the mean-field energies.  The Fermi level is the HOMO/LUMO midpoint of
{e^(n)}.

A constant C_m is subtracted from the imaginary-axis integrand and its integral added back
analytically, int_0^inf a / (a^2 + nu^2) dnu = (pi/2) sign(a) with a = omega - e_m (an exact
identity for any C_m; Holzer Eq. 46).  With C_m = W^c_pm,pm(0 + i eta), the limit of the
broadened residue as omega -> e_m, Sigma^c is continuous when omega crosses a pole e_m of G,
which evGW converges onto (omega -> e_p of the previous cycle); a residue at e_m = omega has
weight +-1/2.  A plain quadrature of the full integrand (pyscf.gw.gw_cd) jumps there by about
W^c(0), and subtracting the imaginary-axis W^c(i0) instead (pyscf.gw.gw_fscd) leaves a jump of
order eta; either makes the iteration end in a two-cycle oscillation instead of converging.
For one cycle the result differs from pyscf.gw.gw_cd_lowmem by the quadrature error of the
static part.

Orbitals outside gw.orbs are scissor-shifted after every cycle
(pyscf.gw.qp_shift.scissor_shift_energies) and enter G and W with the shifted energies, as in
pyscf.gw.evgw_fscd.  The converged gw.mo_energy is therefore complete.

Compared with pyscf.gw.evgw_fscd the residues are evaluated exactly, at a cost of one
dielectric matrix per residue and cycle; intended for small windows and for analytic
BSE@evGW gradients (pyscf.grad.bse_qp), which need the exact self-consistent solution.

Ref: C. Holzer, arXiv:2611.12617 (2026), Sec. 3.2 (evGW gradients).
'''

import time
import numpy as np
import scipy.linalg as sla
from scipy.optimize import newton

from pyscf import lib
from pyscf.lib import logger, diis, temporary_env
from pyscf.gw.gw_cd_lowmem import GWCDLowMem
from pyscf.gw.gw_fscd import get_W_diag, _dielectric
from pyscf.gw.qp_shift import scissor_shift_energies
from pyscf.gw.utils.ac_grid import _get_scaled_legendre_roots

einsum = lib.einsum


def residues(ef, omega, mo_energy_g):
    '''Orbitals m with a residue in Sigma^c(omega) and their weights f_m: +1 for
    e_F < e_m < omega, -1 for omega < e_m < e_F, +-1/2 for e_m = omega.'''
    if omega > ef:
        idx = np.where((mo_energy_g <= omega) & (mo_energy_g > ef))[0]
        fm = np.where(mo_energy_g[idx] == omega, 0.5, 1.0)
    else:
        idx = np.where((mo_energy_g >= omega) & (mo_energy_g < ef))[0]
        fm = np.where(mo_energy_g[idx] == omega, -0.5, -1.0)
    return idx, fm


def get_sigmaR_diag(ef, omega, p, mo_energy_g, mo_energy_w, Lpq, nocc, eta, max_memory=4000):
    '''Residue part of Sigma^c_pp(omega): residue positions from mo_energy_g, screening from
    mo_energy_w.'''
    naux = Lpq.shape[0]
    words = max(int(max(max_memory - lib.current_memory()[0], 100) * 0.5e6 / 8) - 4 * naux * naux, 1)
    sigmaR = 0j
    for m, fm in zip(*residues(ef, omega, mo_energy_g)):
        eps = _dielectric(Lpq, nocc, mo_energy_w, abs(mo_energy_g[m] - omega), eta, words)
        lpm = Lpq[:, p, m]
        vec = sla.solve(eps.T, lpm, check_finite=False, overwrite_a=True, assume_a='sym')
        vec -= lpm
        sigmaR += fm * np.dot(lpm, vec)
    return sigmaR


def get_sigma_diag(ef, omega, p, mo_energy_g, mo_energy_w, Lpq, nocc, Wmn, Wmn0, freqs, wts, eta,
                   max_memory=4000):
    '''Sigma^c_pp(omega).  Wmn (nw, nmo) and Wmn0 (nmo,) are W^c_pm,pm(i nu) and the broadened
    W^c_pm,pm(0 + i eta) of orbital p for the screening of mo_energy_w.'''
    sign = np.sign(ef - mo_energy_g)
    emo = omega - 1j * eta * sign - mo_energy_g
    g0 = wts[None, :] * emo[:, None] / ((emo**2)[:, None] + (freqs**2)[None, :])
    sigmaI = -einsum('mw,wm', g0, Wmn - Wmn0[None, :]) / np.pi
    sigmaI -= .5 * np.dot(np.sign(omega - mo_energy_g), Wmn0)
    return sigmaI + get_sigmaR_diag(ef, omega, p, mo_energy_g, mo_energy_w, Lpq, nocc, eta, max_memory)


def kernel(gw):
    '''CD-evGW kernel.  Returns (conv, conv_inds, mo_energy).'''
    mf = gw._scf
    log = logger.new_logger(gw)
    nocc = gw.nocc
    mo_coeff = np.asarray(gw.mo_coeff)
    e_mf = np.asarray(mf.mo_energy, dtype=float)
    nmo = e_mf.size
    orbs = list(range(nmo)) if gw.orbs is None else sorted(set(gw.orbs))
    if gw.Lpq is None:
        with temporary_env(gw.with_df, verbose=0), temporary_env(gw.mol, verbose=0):
            gw.Lpq = gw.ao2mo(mo_coeff)
    Lpq = gw.Lpq

    with temporary_env(mf, verbose=0):
        v_mf = mo_coeff.T @ (mf.get_veff() - mf.get_j()) @ mo_coeff
    gw.vxc = v_mf
    gw.vk = vk = gw.get_sigma_exchange(mo_coeff=mo_coeff)
    vxx = np.diag(vk) - np.diag(v_mf)
    freqs, wts = _get_scaled_legendre_roots(gw.nw)

    gw_diis = None
    if gw.diis_space and gw.diis_space > 0:
        gw_diis = diis.DIIS(gw, gw.diis_file)
        gw_diis.space = gw.diis_space

    # each cycle's quasiparticle equations must be solved more tightly than the self-consistency
    qpe_tol = min(gw.qpe_tol, .1 * gw.conv_tol)
    mo_energy = e_mf.copy()
    conv = False
    conv_inds = np.zeros(nmo, dtype=int)
    for cycle in range(max(1, gw.max_cycle)):
        ef = gw.get_ef(mo_energy=mo_energy)
        e_w = e_mf if gw.W0 else mo_energy
        Wmn = get_W_diag(Lpq, nocc, e_w, freqs, [(orbs, slice(0, nmo))], max_memory=gw.max_memory)[0]
        Wmn0 = get_W_diag(Lpq, nocc, e_w, [0.], [(orbs, slice(0, nmo))], eta=gw.eta,
                          max_memory=gw.max_memory)[0][0]
        win_old = mo_energy[orbs]
        win_new = win_old.copy()
        conv_inds[:] = 0
        for ip, p in enumerate(orbs):
            def quasiparticle(omega):
                sigma = get_sigma_diag(ef, omega, p, mo_energy, e_w, Lpq, nocc, Wmn[:, ip], Wmn0[ip],
                                       freqs, wts, gw.eta, gw.max_memory).real
                return omega - e_mf[p] - (sigma + vxx[p])
            try:
                win_new[ip] = newton(quasiparticle, mo_energy[p], tol=qpe_tol, maxiter=gw.qpe_max_iter)
                conv_inds[p] = 1
            except RuntimeError:
                log.warn('QP equation for orbital %d did not converge in cycle %d', p, cycle + 1)
        failed = conv_inds[orbs] == 0
        if gw_diis is not None and cycle >= gw.diis_start_cycle:
            win_new = gw_diis.update(win_new)
        qp = e_mf.copy()
        qp[orbs] = win_new
        mo_energy = scissor_shift_energies(qp, e_mf, mf.mo_occ, orbs,
                                           log=log if log.verbose >= logger.DEBUG else None)
        diff = np.abs(win_new - win_old).max()
        log.info('CD-%s cycle %d  max|dE| = %.3e Ha', 'evGW0' if gw.W0 else 'evGW', cycle + 1, diff)
        if diff < gw.conv_tol and not failed.any():
            conv = True
            break
    gw.cycle = cycle + 1
    if conv:
        log.info('CD-%s converged in %d cycles', 'evGW0' if gw.W0 else 'evGW', gw.cycle)
    else:
        log.warn('CD-%s not converged in %d cycles', 'evGW0' if gw.W0 else 'evGW', gw.cycle)
    if gw.verbose >= logger.DEBUG:
        with np.printoptions(threshold=nmo):
            log.debug('  evGW mo_energy =\n%s', mo_energy)
    return conv, conv_inds, mo_energy


class EVGWCD(GWCDLowMem):
    '''Eigenvalue self-consistent GW (evGW / evGW0) with canonical contour deformation.

    Attributes (in addition to GWCDLowMem):
        orbs : list of int
            Window of orbitals solved explicitly (default: all).  The others are scissor-shifted
            every cycle and enter G and W with the shifted energies.
        W0 : bool
            evGW0: keep the screening at the mean-field energies (default False, i.e. evGW).
        max_cycle : int
            Maximum number of cycles (default 50).
        conv_tol : float
            Convergence threshold on max |e^(n+1) - e^(n)| over the window (Ha, default 1e-6).
            The quasiparticle equations of each cycle are solved to min(qpe_tol, conv_tol / 10).
            Analytic gradients (pyscf.grad.bse_qp) assume the self-consistent solution;
            tighten to about 1e-9 for them.
        diis_space, diis_start_cycle, diis_file : DIIS on the window energies (default off).

    Saved results:
        mo_energy : quasiparticle energies of all orbitals (window from GW, others
            scissor-shifted).
        converged, conv_inds, cycle, vk, vxc
    '''

    def __init__(self, mf, frozen=None, auxbasis=None):
        super().__init__(mf, frozen=frozen, auxbasis=auxbasis)
        self.W0 = False
        self.max_cycle = 50
        self.conv_tol = 1e-6
        self.diis_space = 0
        self.diis_start_cycle = 1
        self.diis_file = None
        self.cycle = None

    def dump_flags(self):
        super().dump_flags()
        log = logger.new_logger(self)
        log.info('evGW0 = %s', self.W0)
        log.info('max cycle = %d  conv_tol = %.1e', self.max_cycle, self.conv_tol)
        log.info('DIIS space = %d  start cycle = %d', self.diis_space, self.diis_start_cycle)

    def kernel(self):
        '''Run CD-evGW (or CD-evGW0 with W0 = True).'''
        if self.frozen not in (None, 0):
            raise NotImplementedError('Frozen orbitals in CD-evGW')
        if self.qpe_linearized:
            raise NotImplementedError('Linearized quasiparticle equations in CD-evGW')
        if self.outcore:
            raise NotImplementedError('CD-evGW keeps the MO integrals in memory (outcore not supported)')
        if self.Lpq is None:
            self.initialize_df(auxbasis=self.auxbasis)
        cput0 = (time.process_time(), time.perf_counter())
        self.dump_flags()
        self.converged, self.conv_inds, self.mo_energy = kernel(self)
        logger.timer(self, 'EVGWCD', *cput0)
        return self.mo_energy
