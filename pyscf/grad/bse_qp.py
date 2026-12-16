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
Response of G0W0 and evGW quasiparticle corrections for BSE@GW gradients (contour
deformation).

Reference:
    C. Holzer, arXiv:2611.12617 (2026), Secs. 3, 3.1 and 3.2.

With e^QP_p = e_p + c_p, the BSE excitation energy depends on the corrections through
w_p = dOmega/de^QP_p, the diagonal of T + D^Pi.  Orbitals outside gw.orbs take the correction
of the nearest corrected orbital, n(s) (pyscf.gw.qp_shift), so their weights are folded onto
those orbitals (Eq. 22).  The corrections of the window I solve

    c_p = sigma_p(e_p + c_p, E; x),    E_s = e_s + c_n(s),
    sigma_p(omega, E) = Sigma^x_pp - v^mf_pp + Re Sigma^c_pp(omega; E),

where E (the internal energies of G and, for evGW, W) are the Kohn-Sham energies for G0W0.
Differentiating gives (1 - J) dc = b with

    J_pq = delta_pq dsigma_p/domega + sum_{s: n(s) = q} dsigma_p/dE_s,
    b_p  = dsigma_p/dx + dsigma_p/domega de_p + sum_s dsigma_p/dE_s de_s,

so that sum_p w_p dc_p = v.b with the adjoint (1 - J)^T v = w (Eqs. 57-60).  For G0W0 the
internal part of J vanishes and v_p = Z_p w_p.  v.b is the derivative of

    Lambda = sum_p v_p sigma_p(omega_p, E; x) + sum_s d_s e_s,   d = v.(dsigma/dE) + v dsigma/domega,

at fixed v, omega_p = e^QP_p and E, and is passed to the Lagrangian of pyscf.grad.bse:

* g^Sigma = dLambda/dB^P_pq (screening response at each frequency as in RI-RPA gradients);
* d_s and the orbital-rotation derivatives Y_rp (Eq. 53), which enter as the density
  D^Sigma_pp = d_p, D^Sigma_rp = (Y_rp - Y_pr) / (2 (e_p - e_r)) for r, p both occupied or both
  virtual (canonical conditions, Eq. 54), contracted with the Fock derivative like T;
* the explicit derivatives of Sigma^x - v^mf = (V_HF - V_KS)[D0] (exact exchange).

At the evGW solution omega_p = E_p lies on the residue of orbital p itself (weight +-1/2), where
Sigma^c_pp has a kink of order eta.  The residue term depends on omega - E_p only, so its
one-sided derivatives cancel in J_pp and in the Kohn-Sham energy weights; the code uses the
symmetric convention (no z-derivative at z = 0).

Sigma^c is differentiated exactly as evaluated by the GW code: pyscf.gw.gw_cd_lowmem (G0W0;
plain quadrature of the imaginary-axis integral) or pyscf.gw.evgw_cd (evGW/evGW0; static part
of the integrand subtracted and integrated analytically), each with broadening eta and one
dielectric matrix per residue.  The frequency derivatives (J, Z) are analytic as well.

Not supported: analytic continuation (GWAC), fsCD, linearized quasiparticle equations,
frozen orbitals, gw.vhf_df.
'''

import numpy as np
import scipy.linalg

from pyscf import lib
from pyscf.lib import logger
from pyscf.gw.gw_fscd import get_W_diag, _dielectric
from pyscf.gw.gw_cd_lowmem import get_sigma_diag as _get_sigma_diag_g0w0
from pyscf.gw.evgw_cd import EVGWCD, residues as _residues_evgw
from pyscf.gw.evgw_cd import get_sigma_diag as _get_sigma_diag_evgw
from pyscf.gw.utils.ac_grid import _get_scaled_legendre_roots


def check_gw(gw):
    from pyscf.gw.gw_cd import GWCD
    if not isinstance(gw, GWCD):
        raise NotImplementedError('Quasiparticle response is implemented for contour-deformation GW '
                                  '(pyscf.gw.gw_cd.GWCD, pyscf.gw.gw_cd_lowmem.GWCDLowMem, '
                                  'pyscf.gw.evgw_cd.EVGWCD) only')
    if getattr(gw, 'frozen', None) not in (None, 0):
        raise NotImplementedError('Quasiparticle response with frozen orbitals')
    if getattr(gw, 'qpe_linearized', False):
        raise NotImplementedError('Quasiparticle response for linearized quasiparticle equations')
    if getattr(gw, 'vhf_df', False):
        raise NotImplementedError('Quasiparticle response with gw.vhf_df')
    if gw.mo_energy is None or np.ndim(gw.mo_energy) != 1:
        raise RuntimeError('Run the restricted GW calculation first.')
    if isinstance(gw, EVGWCD) and not gw.converged:
        raise RuntimeError('evGW is not converged; the quasiparticle response needs the self-consistent '
                           'solution (tighten gw.conv_tol, e.g. 1e-9).')
    conv_inds = getattr(gw, 'conv_inds', None)
    if conv_inds is not None and not all(conv_inds[p] for p in corrected_orbitals(gw)):
        raise RuntimeError('Quasiparticle equations are not converged for all orbitals in gw.orbs.')


def corrected_orbitals(gw):
    nmo = len(gw._scf.mo_energy)
    orbs = range(nmo) if gw.orbs is None else gw.orbs
    return np.unique(np.asarray(list(orbs), dtype=int))


def scissor_map(orbs, mo_energy_mf, mo_occ):
    '''n(s): the corrected orbital whose correction orbital s takes in
    pyscf.gw.qp_shift.scissor_shift_energies (n(s) = s for s in orbs).'''
    nmo = len(mo_energy_mf)
    computed = np.zeros(nmo, dtype=bool)
    computed[orbs] = True
    nmap = np.arange(nmo)
    occ = np.asarray(mo_occ) > 0
    for mask in (occ, ~occ):
        ref = np.where(computed & mask)[0]
        todo = np.where(~computed & mask)[0]
        if todo.size:
            nmap[todo] = ref[np.abs(mo_energy_mf[todo][:, None] - mo_energy_mf[ref][None, :]).argmin(axis=1)]
    return nmap


def fold_weights(w, orbs, mo_energy_mf, mo_occ):
    '''Weights of the corrected orbitals including those of the orbitals that take their
    correction by the scissor shift (Eq. 22): wt_q = sum_{s: n(s) = q} w_s.'''
    wt = np.zeros(len(w))
    np.add.at(wt, scissor_map(orbs, mo_energy_mf, mo_occ), w)
    return wt


def fermi_level(mo_energy, nocc):
    return .5 * (mo_energy[nocc - 1] + mo_energy[nocc])


class SigmaModel:
    '''Energies and conventions of the correlation self-energy of a GW object.

    e_g : energies in G (imaginary-axis kernel, residue positions)
    e_w : energies in the response function of W
    static : the static part of the imaginary-axis integrand is subtracted (pyscf.gw.evgw_cd)
    '''

    def __init__(self, gw):
        mo_ks = np.asarray(gw._scf.mo_energy)
        self.nocc = gw.nocc
        self.eta = gw.eta
        self.nw = gw.nw
        self.evgw = isinstance(gw, EVGWCD)
        if self.evgw:
            self.e_g = np.asarray(gw.mo_energy, dtype=float)
            self.e_w = mo_ks if gw.W0 else self.e_g
            self.ef = gw.get_ef(mo_energy=self.e_g)
            self.static = True
        else:
            self.e_g = self.e_w = mo_ks
            self.ef = fermi_level(mo_ks, self.nocc)
            self.static = False
        self.w_internal = self.evgw and not gw.W0

    def residues(self, omega):
        if self.static:
            return _residues_evgw(self.ef, omega, self.e_g)
        e = self.e_g
        if omega > self.ef:
            idx = np.where((e < omega) & (e > self.ef))[0]
            return idx, np.ones(idx.size)
        idx = np.where((e > omega) & (e < self.ef))[0]
        return idx, -np.ones(idx.size)


def sigma_c(model, B, orbs, omegas, max_memory=4000):
    '''Re Sigma^c_pp(omega_p) for p in orbs, as evaluated by the GW code.'''
    freqs, wts = _get_scaled_legendre_roots(model.nw)
    nmo = B.shape[1]
    grp = [(list(orbs), slice(0, nmo))]
    Wmn = get_W_diag(B, model.nocc, model.e_w, freqs, grp, max_memory=max_memory)[0]
    out = []
    if model.static:
        Wmn0 = get_W_diag(B, model.nocc, model.e_w, [0.], grp, eta=model.eta, max_memory=max_memory)[0][0]
        for k, (p, om) in enumerate(zip(orbs, omegas)):
            out.append(_get_sigma_diag_evgw(model.ef, om, p, model.e_g, model.e_w, B, model.nocc, Wmn[:, k],
                                            Wmn0[k], freqs, wts, model.eta, max_memory).real)
    else:
        for k, (p, om) in enumerate(zip(orbs, omegas)):
            out.append(_get_sigma_diag_g0w0(model.ef, om, p, model.e_g, B, model.nocc, Wmn[:, k], freqs, wts,
                                            model.eta, max_memory).real)
    return np.array(out)


def _words(naux, max_memory):
    return max(int(max(max_memory - lib.current_memory()[0], 100) * 0.5e6 / 8) - 4 * naux * naux, 1)


def _imag_kernel(model, omega, nu, wt):
    '''g0 = w e / (e^2 + nu^2) and dg0/de with e = omega - i eta sign - e_g (all orbitals), so
    dg0/domega = dg0/de and dg0/de_m = -dg0/de.'''
    e = omega - 1j * model.eta * np.sign(model.ef - model.e_g) - model.e_g
    den = e**2 + nu**2
    return wt * e / den, wt * (nu**2 - e**2) / den**2


def sigma_c_domega(model, B, orbs, omegas, max_memory=4000):
    '''d Re Sigma^c_pp(omega)/d omega at omega_p (analytic derivative of the discretized
    self-energy; the residue set is piecewise constant in omega).'''
    naux = B.shape[0]
    nocc = model.nocc
    o, vs = slice(0, nocc), slice(nocc, None)
    Bov = B[:, o, vs]
    freqs, wts = _get_scaled_legendre_roots(model.nw)
    words = _words(naux, max_memory)
    out = np.zeros(len(orbs))
    eye = np.eye(naux)
    cst = []
    if model.static:
        X0m1 = scipy.linalg.inv(_dielectric(B, nocc, model.e_w, 0., model.eta, words)) - eye
        cst = [np.einsum('Pm,Pm->m', B[:, p, :], X0m1.dot(B[:, p, :])) for p in orbs]
    for nu, wt in zip(freqs, wts):
        Mm1 = scipy.linalg.inv(_dielectric(B, nocc, model.e_w, nu, None, words)) - eye
        for k, (p, om) in enumerate(zip(orbs, omegas)):
            Wpm = np.einsum('Pm,Pm->m', B[:, p, :], Mm1.dot(B[:, p, :]))
            if model.static:
                Wpm = Wpm - cst[k]
            dg0 = _imag_kernel(model, om, nu, wt)[1]
            out[k] -= np.dot(dg0, Wpm).real / np.pi
    eia = model.e_w[o, None] - model.e_w[None, vs]
    for k, (p, om) in enumerate(zip(orbs, omegas)):
        for m, fm in zip(*model.residues(om)):
            z = abs(model.e_g[m] - om)
            Xb = scipy.linalg.solve(_dielectric(B, nocc, model.e_w, z, model.eta, words).T, B[:, p, m],
                                    check_finite=False, overwrite_a=True, assume_a='sym')
            u = lib.einsum('Pia,P->ia', Bov, Xb)
            fz = 2 * (-1. / (z + eia + 2j * model.eta)**2 + 1. / (-z + eia)**2)
            out[k] += (fm * np.sum(fz * u**2) * -np.sign(model.e_g[m] - om)).real
    return out


def _real_axis_term(B, Bov, nocc, e_w, eta, z, coef, p, cols, words, g, d_w):
    '''Derivatives of Re sum_m coef_m W^c_pm,pm(z + i eta) for m in cols (complex coef);
    accumulates into g and d_w and returns (value, Xb - b) with Xb = eps(z)^-1 b.'''
    naux, nvir = Bov.shape[0], Bov.shape[2]
    b = B[:, p, cols]
    Xb = scipy.linalg.solve(_dielectric(B, nocc, e_w, z, eta, words).T, b,
                            check_finite=False, overwrite_a=True, assume_a='sym')
    Wm = np.einsum('Pm,Pm->m', b, Xb) - np.einsum('Pm,Pm->m', b, b)
    value = np.dot(coef, Wm).real
    if g is not None:
        g[:, p, cols] += 2 * (coef * (Xb - b)).real
    gc = (Xb * coef).dot(Xb.T)
    GB = lib.dot(gc, Bov.reshape(naux, -1)).reshape(naux, nocc, nvir)
    eia = e_w[:nocc, None] - e_w[None, nocc:]
    t1 = 1. / (z + eia + 2j * eta)
    t2 = 1. / (-z + eia)
    if g is not None:
        g[:, :nocc, nocc:] += 2 * (2 * (t1 + t2) * GB).real
    t = np.einsum('Pia,Pia->ia', Bov, GB)
    de = (-2 * (t1**2 + t2**2) * t).real
    d_w[:nocc] += de.sum(axis=1)
    d_w[nocc:] -= de.sum(axis=0)
    dz = (2 * (-t1**2 + t2**2) * t).real.sum()
    return value, Wm, dz


def sigma_c_partials(model, B, orbs, omegas, v, want_g=True, max_memory=4000):
    '''Derivatives of Lambda_c = sum_p v_p Re Sigma^c_pp(omega_p) at fixed omega_p.

    Returns (value, g, d_g, d_w): g = dLambda_c/dB^P_pq (None unless want_g), d_g and d_w the
    derivatives with respect to the energies in G and in W.
    '''
    naux, nmo = B.shape[:2]
    nocc = model.nocc
    nvir = nmo - nocc
    o, vs = slice(0, nocc), slice(nocc, None)
    Bov = B[:, o, vs]
    e_g, e_w = model.e_g, model.e_w
    freqs, wts = _get_scaled_legendre_roots(model.nw)
    dkc = e_w[None, vs] - e_w[o, None]
    words = _words(naux, max_memory)
    g = np.zeros_like(B) if want_g else None
    d_g = np.zeros(nmo)
    d_w = np.zeros(nmo)
    value = 0.
    eye = np.eye(naux)
    active = [(p, om, vp) for p, om, vp in zip(orbs, omegas, v) if vp != 0]

    # static subtraction: -1/pi sum_mn g0_mn (W_mn - C_m) - 1/2 sum_m sign(omega - e_m) C_m with
    # C_m = W^c_pm,pm(0 + i eta), i.e. the terms in C are sum_m A0_m C_m,
    # A0_m = v (sum_n g0_mn / pi - sign(omega - e_m) / 2), and the quadrature below uses W only
    if model.static:
        for p, om, vp in active:
            g0sum = np.zeros(nmo, dtype=complex)
            dg0sum = np.zeros(nmo, dtype=complex)
            for nu, wt in zip(freqs, wts):
                g0, dg0 = _imag_kernel(model, om, nu, wt)
                g0sum += g0
                dg0sum += dg0
            coef = vp * (g0sum / np.pi - .5 * np.sign(om - e_g))
            val, Wm, _ = _real_axis_term(B, Bov, nocc, e_w, model.eta, 0., coef, p, slice(0, nmo), words, g, d_w)
            value += val
            # e_g dependence of A0 (dg0/de_m = -dg0/de)
            d_g -= (vp / np.pi * dg0sum * Wm).real

    # imaginary-axis quadrature: -1/pi sum_mn g0_mn (W^c_pm,pm(i nu_n) [- C_m])
    for nu, wt in zip(freqs, wts):
        M = scipy.linalg.inv(_dielectric(B, nocc, e_w, nu, None, words))
        Mm1 = M - eye
        gam = np.zeros((naux, naux))
        for p, om, vp in active:
            bp = B[:, p, :]
            Wb = Mm1.dot(bp)
            Wpm = np.einsum('Pm,Pm->m', bp, Wb)
            g0, dg0 = _imag_kernel(model, om, nu, wt)
            a = -vp / np.pi * g0.real
            value += np.dot(a, Wpm)
            d_g += (vp / np.pi * dg0).real * Wpm
            if want_g:
                g[:, p, :] += 2 * a * Wb
            gam += (bp * a).dot(bp.T)
        gbar = M.dot(gam).dot(M)
        # Pi = -4 sum_kc B B f(D),  f = D / (D^2 + nu^2)
        f = dkc / (dkc**2 + nu**2)
        fp = (nu**2 - dkc**2) / (dkc**2 + nu**2)**2
        GB = lib.dot(gbar, Bov.reshape(naux, -1)).reshape(naux, nocc, nvir)
        if want_g:
            g[:, o, vs] -= 8 * f * GB
        ekc = -4 * fp * np.einsum('Pkc,Pkc->kc', Bov, GB)
        d_w[vs] += ekc.sum(axis=0)
        d_w[o] -= ekc.sum(axis=1)

    # residues: sum_m f_m W^c_pm,pm(|e_m - omega| + i eta)
    for p, om, vp in active:
        for m, fm in zip(*model.residues(om)):
            z = abs(e_g[m] - om)
            val, _, dz = _real_axis_term(B, Bov, nocc, e_w, model.eta, z, np.array([vp * fm]), p,
                                         slice(m, m + 1), words, g, d_w)
            value += val
            d_g[m] += np.sign(e_g[m] - om) * dz
    return value, g, d_g, d_w


def _hf_minus_ks(mf, dm):
    '''(V_HF - V_KS)[dm], two-electron part (zero for Hartree-Fock references).'''
    vj, vk = mf.get_jk(mf.mol, dm, hermi=1)
    v_hf = vj - .5 * vk
    return v_hf - (mf.get_veff(mf.mol, dm) if hasattr(mf, 'xc') else v_hf)


def adjoint_weights(model, B, orbs, omegas, wt, nmap, max_memory=4000):
    '''Solve (1 - J)^T v = wt (Eq. 59).  Returns (v, dsigma/domega).'''
    dsdw = sigma_c_domega(model, B, orbs, omegas, max_memory)
    jac = np.diag(dsdw)
    if model.evgw:
        nmo = B.shape[1]
        for k, p in enumerate(orbs):
            unit = np.zeros(len(orbs))
            unit[k] = 1.
            _, _, dg, dw = sigma_c_partials(model, B, orbs, omegas, unit, want_g=False, max_memory=max_memory)
            dint = dg + dw if model.w_internal else dg
            row = np.zeros(nmo)
            np.add.at(row, nmap, dint)
            jac[k] += row[orbs]
    v = np.linalg.solve((np.eye(len(orbs)) - jac).T, wt)
    return v, dsdw


def qp_response_terms(bse_grad, B, w):
    '''Additional Lagrangian terms of sum_p w_p dc_p for pyscf.grad.bse.solve_lagrangian.'''
    gw = bse_grad.gw
    check_gw(gw)
    log = logger.new_logger(bse_grad)
    mf = bse_grad._scf
    mol = mf.mol
    mo_coeff = mf.mo_coeff
    mo_ks = mf.mo_energy
    nmo = len(mo_ks)
    nocc = bse_grad.nocc
    o, vs = slice(0, nocc), slice(nocc, None)
    model = SigmaModel(gw)
    orbs = corrected_orbitals(gw)
    omegas = np.asarray(gw.mo_energy)[orbs]
    nmap = scissor_map(orbs, mo_ks, mf.mo_occ)
    wt = np.zeros(nmo)
    np.add.at(wt, nmap, w)
    wt = wt[orbs]
    v, dsdw = adjoint_weights(model, B, orbs, omegas, wt, nmap, bse_grad.max_memory)
    log.debug('QP response (%s): orbs %s\n  w %s\n  v %s', 'evGW' if model.evgw else 'G0W0', orbs, wt, v)

    value, g, d_g, d_w = sigma_c_partials(model, B, orbs, omegas, v, max_memory=bse_grad.max_memory)
    # every internal energy follows the Kohn-Sham energy: E_s = e_s + c_n(s)
    d = d_g + d_w
    d[orbs] += v * dsdw

    # Sigma^x - v^mf = (V_HF - V_KS)[D0]
    lag = np.zeros((nmo, nmo))
    dv_ao = None
    if hasattr(mf, 'xc'):
        vdiff = mo_coeff.T.dot(_hf_minus_ks(mf, mf.make_rdm1())).dot(mo_coeff)
        lag[:, orbs] += 2 * v * vdiff[:, orbs]
        dv_ao = (mo_coeff[:, orbs] * v).dot(mo_coeff[:, orbs].T)
        vj, vk = mf.get_jk(mol, dv_ao, hermi=1)
        resp = (vj - .5 * vk) - mf.gen_response(singlet=None, hermi=1)(dv_ao)
        lag[:, o] += 4 * mo_coeff.T.dot(resp).dot(mo_coeff[:, o])

    # Y = Q^Sigma + explicit rotation terms; D^Sigma from the canonical conditions
    from pyscf.grad.bse import ri_lagrangian
    y = ri_lagrangian(B, g, bse_grad.max_memory) + lag
    dsig = np.diag(d)
    de = mo_ks[None, :] - mo_ks[:, None]   # e_p - e_r at [r, p]
    for blk in (o, vs):
        ya = y[blk, blk] - y[blk, blk].T
        den = de[blk, blk]
        mask = abs(den) > 1e-8
        off = np.zeros_like(ya)
        off[mask] = ya[mask] / (2 * den[mask])
        dsig[blk, blk] += off
        if np.any(~mask & (abs(ya) > 1e-6) & ~np.eye(len(den), dtype=bool)):
            log.warn('Antisymmetric orbital-rotation terms within degenerate Kohn-Sham levels are '
                     'neglected in the quasiparticle response (accidental degeneracy?)')

    def grad_ao(atmlst):
        if dv_ao is None:
            return 0
        from pyscf.grad.bse import fock_deriv_contraction, _xc_coefficients
        omega, alpha, hyb = _xc_coefficients(mf)
        coeffs = (0., -.5 * (1 - hyb), .5 * (alpha - hyb), -1.)
        return fock_deriv_contraction(bse_grad, dv_ao, atmlst, with_hcore=False, coeffs=coeffs)

    return {'g': g, 'dm': dsig, 'lag': lag, 'grad_ao': grad_ao, 'v': v, 'w': wt, 'orbs': orbs,
            'sigma_c': value}
