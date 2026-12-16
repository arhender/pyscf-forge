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
Analytic nuclear gradients, relaxed densities and dipole moments of excited states from the
static-screening Bethe-Salpeter equation (BSE@GW), restricted closed-shell references.

References:
    C. Holzer, Analytic GW-Bethe-Salpeter gradients with quasiparticle response in the
    resolution of the identity, arXiv:2611.12617 (2026).
    F. Furche, R. Ahlrichs, J. Chem. Phys. 117, 7433 (2002).

Theory
------
The excited-state energy is E = E_KS + Omega, where Omega is the BSE excitation energy of
pyscf.gw.bse (static screened W(0), RI integrals B^P_pq = sum_R (pq|R) [J^-1/2]_RP).  With
X+- = X +- Y normalized to <X+|X-> = X.X - Y.Y = 1,

    Omega = 1/2 <X+|A+B|X+> + 1/2 <X-|A-B|X->,
    A_ia,jb = delta_ij delta_ab (e_a - e_i) + 2 (ia|jb) - W_ij,ab,   B_ia,jb = 2 (ia|jb) - W_ib,aj,
    W_pq,rs = sum_PQ B^P_pq M_PQ B^Q_rs,   M = (1 - Pi)^-1,   Pi_PQ = -4 sum_kc B^P_kc B^Q_kc / (e_c - e_k),

without the Coulomb terms for triplets and with B = 0, Y = 0 in the Tamm-Dancoff
approximation.  e_p are quasiparticle energies e_p^KS + c_p (in A and in Pi).

Gradients use the Lagrangian of TDDFT gradients (Furche and Ahlrichs) with the BSE kernel:

* All two-electron terms of Omega depend on the RI integrals only.  g^P_pq = dOmega/dB^P_pq
  collects the Coulomb term, the screened-exchange term at frozen M and the response of the
  screening, -8 C^P_kc with C^P_kc = sum_Q [M Gamma M]_PQ B^Q_kc / (e_c - e_k) (Holzer Eqs.
  11-16).  g enters the orbital Lagrangian through Q_rp = sum_Pq B^P_rq (g^P_pq + g^P_qp) and
  the integral derivatives through (mu nu|R)^x and the metric (R|S)^x (Eqs. 19-21).
* The derivative with respect to the occupied-occupied and virtual-virtual elements of the
  (quasiparticle) Fock matrix is the unrelaxed difference density T (Eqs. 8-10) plus the
  screening density D^Pi (Eqs. 17-18).
* Quasiparticle corrections c_p are kept fixed (Holzer Sec. 3.3).  The re-canonicalization of
  the Kohn-Sham orbitals then scales the off-diagonal elements of T and D^Pi by
  r_pq = (e^QP_q - e^QP_p) / (e^KS_q - e^KS_p) (Eq. 61; r_pq = 1 within degenerate levels).
* The orbital relaxation is that of the Kohn-Sham reference (full exchange-correlation
  kernel in the Z-vector equation); the BSE A matrix itself contains no f_xc.

The relaxed difference density P = r*(T + D^Pi) + Z gives the excited-state dipole moment
mu_N = mu_0 - Tr(P r).  The derivative of the quasiparticle corrections themselves (Holzer Secs.
3.1-3.2) is not included, so nuclear gradients are those of E_KS + Omega with c_p held fixed.

Memory: the RI integrals B and the derivative g = dOmega/dB (each naux * nmo^2) are held in
memory, plus one naux * nao^2 array in the integral-derivative step; all other three-index
quantities (AO integrals and their derivatives, screened integrals M B) are processed in blocks
of auxiliary functions bounded by max_memory.

Limitations: closed-shell restricted references, no frozen orbitals, conventional (not
density-fitted) mean field, no grid response of the exchange-correlation terms (as in
pyscf.grad.tdrks).
'''

import copy
import functools
import types

import numpy as np
import scipy.linalg

from pyscf import lib
from pyscf import df
from pyscf.lib import logger
from pyscf.scf import cphf
from pyscf.scf import hf
from pyscf.grad import rhf as rhf_grad
from pyscf.grad import tdrks

# Off-diagonal energy differences below this are treated as degenerate (r_pq = 1).
DEGEN_THRESH = 1e-6


def _free_words(max_memory, frac=.5):
    '''Doubles available for temporaries: frac of what is left under max_memory (MB).'''
    return max(int((max_memory - lib.current_memory()[0]) * frac * 1e6 / 8), 1)


def _aux_shell_blocks(auxmol, max_naux):
    '''Consecutive ranges of auxiliary shells with at most max_naux functions each (at least
    one shell per range).  Returns a list of (shell0, shell1, ao0, ao1).'''
    ao_loc = auxmol.ao_loc
    blocks = []
    s0 = 0
    for sh in range(1, auxmol.nbas + 1):
        if sh == auxmol.nbas or ao_loc[sh + 1] - ao_loc[s0] > max_naux:
            blocks.append((s0, sh, ao_loc[s0], ao_loc[sh]))
            s0 = sh
    return blocks


def _solve_triangular_inplace(low, a, trans, max_memory):
    '''a <- L^-1 a (trans=False) or L^-T a (trans=True) for a 2D array a (naux, n), in blocks
    of columns.'''
    naux, ncol = a.shape
    blk = max(1, min(ncol, _free_words(max_memory) // max(2 * naux, 1)))
    for c0, c1 in lib.prange(0, ncol, blk):
        a[:, c0:c1] = scipy.linalg.solve_triangular(low, a[:, c0:c1], lower=True, trans=int(trans),
                                                    check_finite=False)
    return a


def build_ri(mol, auxbasis, mo_coeff, max_memory=2000):
    '''RI factors of the MO integrals.

    The three-center integrals are generated and transformed in blocks of auxiliary shells,
    and the Cholesky solve is done in place, so apart from B only blocks bounded by
    max_memory (MB) are held.

    Returns:
        B : (naux, nmo, nmo) array, B = L^-1 (R|pq) with J = L L^T the Cholesky factor
            of the Coulomb metric J_RS = (R|S).
        auxmol : auxiliary Mole object.
        low : the lower-triangular Cholesky factor L.
    '''
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    j2c = auxmol.intor('int2c2e', hermi=1)
    low = scipy.linalg.cholesky(j2c, lower=True)
    del j2c
    nao, nmo = mo_coeff.shape
    naux = auxmol.nao
    B = np.empty((naux, nmo, nmo))
    # per auxiliary function: AO integrals, half-transformed and transformed blocks
    max_naux = _free_words(max_memory) // (nao * nao + nao * nmo + nmo * nmo)
    for b0, b1, q0, q1 in _aux_shell_blocks(auxmol, max(max_naux, 1)):
        int3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1', shls_slice=(0, mol.nbas, 0, mol.nbas, b0, b1))
        B[q0:q1] = lib.einsum('mnR,mp,nq->Rpq', int3c.reshape(nao, nao, q1 - q0), mo_coeff, mo_coeff)
        del int3c
    _solve_triangular_inplace(low, B.reshape(naux, -1), False, max_memory)
    return B, auxmol, low


def ri_lagrangian(B, g, max_memory=2000):
    '''Q_rp = sum_Pq B^P_rq (g^P_pq + g^P_qp), accumulated over blocks of auxiliary functions.'''
    naux, nmo = B.shape[:2]
    blk = max(1, min(naux, _free_words(max_memory) // max(3 * nmo * nmo, 1)))
    qmat = np.zeros((nmo, nmo))
    for p0, p1 in lib.prange(0, naux, blk):
        gs = g[p0:p1] + g[p0:p1].transpose(0, 2, 1)
        qmat += lib.einsum('Prq,Pqp->rp', B[p0:p1], gs)
    return qmat


def _aux_ranges(naux, words_per_aux, max_memory):
    '''Blocks of auxiliary functions with temporaries of words_per_aux doubles per function.'''
    blk = max(1, min(naux, _free_words(max_memory) // max(int(words_per_aux), 1)))
    return lib.prange(0, naux, blk)


def _screening_matrix(Bov, dkc):
    '''M = (1 - Pi(0))^-1 for the restricted, spin-summed static response (Bov contiguous).'''
    naux = Bov.shape[0]
    Pi = -4.0 * lib.dot((Bov / dkc).reshape(naux, -1), Bov.reshape(naux, -1).T)
    return np.linalg.inv(np.eye(naux) - Pi)


def _screened_rows(M, B, p0, p1):
    '''(M B)[p0:p1] for all orbital pairs.'''
    naux, nmo = B.shape[:2]
    return lib.dot(M[p0:p1], B.reshape(naux, -1)).reshape(p1 - p0, nmo, nmo)


def bse_energy(B, mo_energy, nocc, x, y, singlet=True, screening=True, max_memory=2000):
    '''Omega as a function of the RI integrals and quasiparticle energies at fixed amplitudes.

    At normalized BSE eigenvectors it equals the excitation energy; used for consistency
    checks of the RI factorization.
    '''
    naux = B.shape[0]
    o, v = slice(0, nocc), slice(nocc, None)
    xp, xm = x + y, x - y
    Bov = np.ascontiguousarray(B[:, o, v])
    dkc = mo_energy[None, v] - mo_energy[o, None]
    M = _screening_matrix(Bov, dkc) if screening else np.eye(naux)
    omega = np.sum(dkc * (x**2 + y**2))
    if singlet:
        omega += 2 * np.sum(lib.einsum('Pia,ia->P', Bov, xp)**2)
    gam = _exchange_gamma(B, nocc, xp, xm, max_memory)
    return omega + np.sum(M * gam)


def bse_residual(B, mo_energy, nocc, omega, x, y, singlet=True, tda=False, screening=True, max_memory=2000):
    '''Norm of the residual of the BSE eigenvalue equation for (omega, x, y).

    Full BSE: (A+B)(x+y) - omega (x-y) and (A-B)(x-y) - omega (x+y); TDA: A x - omega x.
    '''
    naux, nmo = B.shape[:2]
    o, v = slice(0, nocc), slice(nocc, None)
    Bov = np.ascontiguousarray(B[:, o, v])
    dkc = mo_energy[None, v] - mo_energy[o, None]
    M = _screening_matrix(Bov, dkc) if screening else np.eye(naux)
    zs = [x] if tda else [x + y, x - y]
    az = [dkc * z for z in zs]
    bz = [np.zeros_like(z) for z in zs]
    if singlet:
        for k, z in enumerate(zs):
            coul = 2 * lib.einsum('Pia,P->ia', Bov, lib.einsum('Pjb,jb->P', Bov, z))
            az[k] += coul
            bz[k] += coul
    # W_A z = sum_P B^P_ij (MB)^P_ab z_jb,  W_B z = sum_P B^P_ib (MB)^P_ja z_jb
    for p0, p1 in _aux_ranges(naux, 2 * nmo * nmo, max_memory):
        bt = _screened_rows(M, B, p0, p1)
        Boo_b = B[p0:p1, o, o]
        for k, z in enumerate(zs):
            az[k] -= lib.einsum('Pij,Paj->ia', Boo_b, lib.einsum('Pab,jb->Paj', bt[:, v, v], z))
            if not tda:
                bz[k] -= lib.einsum('Pib,Pab->ia', Bov[p0:p1], lib.einsum('Pja,jb->Pab', bt[:, o, v], z))
    if tda:
        return np.linalg.norm(az[0] - omega * x)
    ap, am = az
    bp, bm = bz
    xp, xm = zs
    return np.sqrt(np.linalg.norm(ap + bp - omega * xm)**2 + np.linalg.norm(am - bm - omega * xp)**2)


def _exchange_gamma(B, nocc, xp, xm, max_memory=2000):
    '''Gamma^W_PQ of Holzer Eq. 12 (symmetrized): Omega_W = sum_PQ M_PQ Gamma^W_PQ, with
    Gamma^W_PQ = -1/2 [Tr(B^P_oo R^Q) + Tr(K^P K^Q) - Tr(L^P L^Q)],
    R = x+ B_vv x+^T + x- B_vv x-^T, K = B_ov x+^T, L = B_ov x-^T (built in auxiliary blocks).'''
    naux, nmo = B.shape[:2]
    o, v = slice(0, nocc), slice(nocc, None)
    R = np.zeros((naux, nocc, nocc))
    K = np.empty((naux, nocc, nocc))
    L = np.empty((naux, nocc, nocc))
    for p0, p1 in _aux_ranges(naux, 2 * nmo * nmo, max_memory):
        Bvv_b = B[p0:p1, v, v]
        for z in (xp, xm):
            R[p0:p1] += lib.einsum('Pib,jb->Pij', lib.einsum('ia,Pab->Pib', z, Bvv_b), z)
        K[p0:p1] = lib.einsum('Pia,ja->Pij', B[p0:p1, o, v], xp)
        L[p0:p1] = lib.einsum('Pia,ja->Pij', B[p0:p1, o, v], xm)
    Boo = np.ascontiguousarray(B[:, o, o]).reshape(naux, -1)
    gam = lib.dot(Boo, R.reshape(naux, -1).T)
    gam += lib.dot(K.reshape(naux, -1), K.transpose(0, 2, 1).reshape(naux, -1).T)
    gam -= lib.dot(L.reshape(naux, -1), L.transpose(0, 2, 1).reshape(naux, -1).T)
    gam *= -0.5
    return 0.5 * (gam + gam.T)


def bse_partials(B, mo_energy, nocc, x, y, singlet=True, screening=True, max_memory=2000):
    '''Explicit derivatives of Omega at fixed amplitudes.

    Returns:
        g : (naux, nmo, nmo), dOmega/dB^P_pq (only the oo, ov and vv blocks are non-zero).
        dm : (nmo, nmo), dOmega/dF_pq for the oo and vv blocks of the quasiparticle Fock
            matrix in a non-canonical basis, i.e. T + D^Pi.

    Apart from g, only blocks of auxiliary functions (bounded by max_memory) and arrays of
    size naux * nocc * nvir are held.
    '''
    naux, nmo = B.shape[:2]
    nvir = nmo - nocc
    o, v = slice(0, nocc), slice(nocc, None)
    xp, xm = x + y, x - y
    Bov = np.ascontiguousarray(B[:, o, v])
    dkc = mo_energy[None, v] - mo_energy[o, None]
    M = _screening_matrix(Bov, dkc) if screening else np.eye(naux)
    if screening:
        gbar = M.dot(_exchange_gamma(B, nocc, xp, xm, max_memory)).dot(M)
    if singlet:
        kc = lib.einsum('Pia,ia->P', Bov, xp)

    g = np.zeros_like(B)
    dm = np.zeros((nmo, nmo))
    dm[v, v] = .5 * (xp.T.dot(xp) + xm.T.dot(xm))
    dm[o, o] = -.5 * (xp.dot(xp.T) + xm.dot(xm.T))
    dab = np.zeros((nvir, nvir))
    dij = np.zeros((nocc, nocc))
    for p0, p1 in _aux_ranges(naux, 3 * nmo * nmo, max_memory):
        gb = g[p0:p1]
        bt = _screened_rows(M, B, p0, p1)   # (M B)[p0:p1], screened exchange with M frozen
        if singlet:
            gb[:, o, v] += 4 * kc[p0:p1, None, None] * xp
        for z, sign in ((xp, 1.), (xm, -1.)):
            gb[:, o, o] -= .5 * lib.einsum('Pib,jb->Pij', lib.einsum('ia,Pab->Pib', z, bt[:, v, v]), z)
            gb[:, v, v] -= .5 * lib.einsum('Pja,jb->Pab', lib.einsum('ia,Pij->Pja', z, bt[:, o, o]), z)
            gb[:, o, v] -= sign * lib.einsum('Pkj,jc->Pkc', lib.einsum('ka,Pja->Pkj', z, bt[:, o, v]), z)
        del bt
        if screening:
            C = lib.dot(gbar[p0:p1], Bov.reshape(naux, -1)).reshape(p1 - p0, nocc, nvir) / dkc
            gb[:, o, v] -= 8 * C
            Bd = Bov[p0:p1] / dkc
            dab += 4 * lib.dot(C.reshape(-1, nvir).T, Bd.reshape(-1, nvir))
            dij -= 4 * lib.dot(C.transpose(1, 0, 2).reshape(nocc, -1), Bd.transpose(1, 0, 2).reshape(nocc, -1).T)
    if screening:
        dm[v, v] += .5 * (dab + dab.T)
        dm[o, o] += .5 * (dij + dij.T)
    return g, dm


def qp_rotation_factors(mo_energy_qp, mo_energy_ks, thresh=DEGEN_THRESH):
    '''r_pq = (e^QP_q - e^QP_p) / (e^KS_q - e^KS_p) (Holzer Eq. 61), 1 for degenerate pairs.'''
    de_ks = mo_energy_ks[None, :] - mo_energy_ks[:, None]
    de_qp = mo_energy_qp[None, :] - mo_energy_qp[:, None]
    r = np.ones_like(de_ks)
    mask = abs(de_ks) > thresh
    r[mask] = de_qp[mask] / de_ks[mask]
    return r


def solve_lagrangian(bse_grad, B, x, y, singlet=True, qp_terms=None):
    '''Orbital Lagrangian and Z-vector for one BSE state.

    qp_terms : callable or None
        qp_terms(w) with w = dOmega/de^QP_p (diagonal of T + D^Pi) returns a dict of additional
        Lagrangian terms ('g', 'dm', 'lag', see relax) for the response of the quasiparticle
        corrections (pyscf.grad.bse_qp).  None keeps the corrections fixed.

    Returns the dict of relax, with dm_unrelaxed = r*(T + D^Pi) (+ D^Sigma).
    '''
    log = logger.new_logger(bse_grad)
    t0 = (logger.process_clock(), logger.perf_counter())
    mo_qp = bse_grad.mo_energy
    g, dm = bse_partials(B, mo_qp, bse_grad.nocc, x, y, singlet, bse_grad.screening, bse_grad.max_memory)
    w = dm.diagonal().copy()
    dm *= qp_rotation_factors(mo_qp, bse_grad._scf.mo_energy)
    t0 = log.timer('BSE explicit derivatives', *t0)
    lag_extra = None
    extra = None
    if qp_terms is not None:
        extra = qp_terms(w)
        g += extra['g']
        dm += extra['dm']
        lag_extra = extra.get('lag')
        t0 = log.timer('quasiparticle response terms', *t0)
    out = relax(bse_grad, B, g, dm, lag_extra)
    out['qp_terms'] = extra
    return out


def relax(bse_grad, B, g, dm, lag_extra=None):
    '''Orbital relaxation for a functional of the RI integrals and the oo/vv Fock matrix.

    g : dE/dB^P_pq;  dm : dE/dF_pq (oo and vv blocks, symmetric; non-canonical basis)
    lag_extra : additional explicit orbital-rotation derivatives dE/dU_rp, or None

    Returns a dict (MO representation) with
        g;  dm_unrelaxed : dm;  z1 : (nvir, nocc) Z-vector;
        dm_relaxed : dm + Z (symmetric);  wdm : energy-weighted density.
    All densities are spin-summed difference densities.
    '''
    log = logger.new_logger(bse_grad)
    t0 = (logger.process_clock(), logger.perf_counter())
    mf = bse_grad._scf
    mo_coeff = mf.mo_coeff
    mo_ks = mf.mo_energy
    nmo = mo_coeff.shape[1]
    nocc = bse_grad.nocc
    nvir = nmo - nocc
    o, v = slice(0, nocc), slice(nocc, None)
    orbo, orbv = mo_coeff[:, o], mo_coeff[:, v]

    qmat = ri_lagrangian(B, g, bse_grad.max_memory)
    vresp = mf.gen_response(singlet=None, hermi=1)
    vmo = mo_coeff.T.dot(vresp(mo_coeff.dot(dm).dot(mo_coeff.T))).dot(mo_coeff)
    lag = qmat + 2 * mo_ks[:, None] * dm
    lag[:, o] += 4 * vmo[:, o]
    if lag_extra is not None:
        lag += lag_extra
    rhs = lag[v, o] - lag[o, v].T

    def fvind(z):
        dmz = orbv.dot(z.reshape(nvir, nocc) * 2).dot(orbo.T)
        return orbv.T.dot(vresp(dmz + dmz.T)).dot(orbo).ravel()
    z1 = cphf.solve(fvind, mo_ks, mf.mo_occ, rhs, max_cycle=bse_grad.cphf_max_cycle,
                    tol=bse_grad.cphf_conv_tol, verbose=log)[0].reshape(nvir, nocc)
    log.timer('Z-vector', *t0)

    dm_relaxed = dm.copy()
    dm_relaxed[v, o] += .5 * z1
    dm_relaxed[o, v] += .5 * z1.T

    zao = orbv.dot(z1).dot(orbo.T)
    vz = mo_coeff.T.dot(vresp(zao + zao.T)).dot(mo_coeff)
    lag_s = .5 * (lag + lag.T)
    wdm = np.zeros((nmo, nmo))
    wdm[v, o] = .5 * (z1 * mo_ks[None, o] + lag[o, v].T)
    wdm[o, v] = wdm[v, o].T
    wdm[o, o] = vz[o, o] + .5 * lag_s[o, o]
    wdm[v, v] = .5 * lag_s[v, v]
    return {'g': g, 'dm_unrelaxed': dm, 'z1': z1, 'dm_relaxed': dm_relaxed, 'wdm': wdm}


def _xc_coefficients(mf):
    '''(omega, alpha, hyb) of the reference; (0, 0, 1) for Hartree-Fock.'''
    if hasattr(mf, 'xc'):
        if mf.do_nlc():
            raise NotImplementedError('BSE gradients with NLC functionals')
        return mf._numint.rsh_and_hybrid_coeff(mf.xc, mf.mol.spin)
    return 0, 0, 1


def fock_deriv_contraction(bse_grad, dm_ao, atmlst, with_hcore=True, coeffs=None):
    '''sum_mn dm_mn dV_mn/dx at fixed MO coefficients (one-electron and two-electron/XC
    derivatives, reference density fixed), for each atom in atmlst.

    V = h (if with_hcore) + cj J[D0] + ck K[D0] + ck_lr K^LR[D0] + cxc V_xc[D0] with
    coeffs = (cj, ck, ck_lr, cxc); the default is the Kohn-Sham Fock matrix of the reference,
    (1, -hyb/2, -(alpha-hyb)/2, 1).
    '''
    mf = bse_grad._scf
    mol = bse_grad.mol
    nao = mol.nao
    mf_grad = mf.nuc_grad_method()
    dm0 = mf.make_rdm1()
    dms = np.asarray((dm0, dm_ao))
    is_ks = hasattr(mf, 'xc')
    omega, alpha, hyb = _xc_coefficients(mf)
    if coeffs is None:
        coeffs = (1., -.5 * hyb, -.5 * (alpha - hyb), 1.)
    cj, ck, ck_lr, cxc = coeffs
    vhf = np.zeros((2, 3, nao, nao))
    if ck != 0:
        vj, vk = mf_grad.get_jk(mol, dms)
        vhf += cj * vj + ck * vk
    elif cj != 0:
        vhf += cj * mf_grad.get_j(mol, dms)
    if omega != 0 and ck_lr != 0:
        vhf += ck_lr * mf_grad.get_k(mol, dms, omega=omega)
    with_xc = is_ks and cxc != 0
    if with_xc:
        shim = types.SimpleNamespace(mol=mol, base=types.SimpleNamespace(_scf=mf),
                                     verbose=bse_grad.verbose, stdout=bse_grad.stdout)
        # dmoo is scaled by 1/2: _contract_xc_kernel multiplies it by 2 (alpha + beta)
        _, f1oo, vxc1, _ = tdrks._contract_xc_kernel(shim, mf.xc, np.zeros((nao, nao)), dm_ao * .5,
                                                    True, False, True, bse_grad.max_memory)
    if with_hcore:
        hcore_deriv = mf_grad.hcore_generator(mol)
    aoslices = mol.aoslice_by_atom()
    de = np.zeros((len(atmlst), 3))
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia, 2:]
        e = np.zeros(3)
        if with_hcore:
            e += lib.einsum('xmn,mn->x', hcore_deriv(ia), dm_ao)
        e += 2 * lib.einsum('xmn,mn->x', vhf[0][:, p0:p1], dm_ao[p0:p1])
        e += 2 * lib.einsum('xmn,mn->x', vhf[1][:, p0:p1], dm0[p0:p1])
        if with_xc:
            e += 2 * cxc * lib.einsum('xmn,mn->x', vxc1[1:, p0:p1], dm_ao[p0:p1])
            e += 2 * cxc * lib.einsum('xmn,mn->x', f1oo[1:, p0:p1], dm0[p0:p1])
        de[k] = e
    return de


def _ri_deriv_contraction(bse_grad, B, g, auxmol, low, atmlst):
    '''sum_Ppq g^P_pq dB^P_pq/dx at fixed MO coefficients (three-center and metric terms).

    With B = L^-1 (R|pq):
        three-center: sum_R,mn Gamma_R,mn (mn|R)^x,  Gamma_R = sum_P [L^-1]_PR C g^P C^T;
        metric:       sum_RS Gamma_RS (R|S)^x,      Gamma_RS = -1/2 [L^-T G L^-1]_RS,
    with G_PQ = sum_pq g^P_pq B^Q_pq (symmetric, as Omega is invariant under orthogonal
    transformations of the auxiliary index; Holzer Eqs. 20-21).  Gamma_R is held in the AO
    basis (one naux x nao x nao array); the derivative integrals are generated in blocks of
    auxiliary shells bounded by max_memory.
    '''
    mol = bse_grad.mol
    max_memory = bse_grad.max_memory
    mo_coeff = bse_grad._scf.mo_coeff
    nao = mol.nao
    naux = B.shape[0]
    gmat = lib.dot(g.reshape(naux, -1), B.reshape(naux, -1).T)
    gmat = .5 * (gmat + gmat.T)
    x = scipy.linalg.solve_triangular(low, gmat, lower=True, trans=1)
    gam_rs = -.5 * scipy.linalg.solve_triangular(low, x.T, lower=True, trans=1).T
    gam_rs = .5 * (gam_rs + gam_rs.T)
    del gmat, x

    # symmetrized Gamma_R,mn + Gamma_R,nm
    gam = np.empty((naux, nao, nao))
    blk = max(1, min(naux, _free_words(max_memory) // max(2 * nao * nao, 1)))
    for p0, p1 in lib.prange(0, naux, blk):
        gam[p0:p1] = lib.einsum('Ppq,mp,nq->Pmn', g[p0:p1], mo_coeff, mo_coeff)
        gam[p0:p1] += gam[p0:p1].transpose(0, 2, 1)
    _solve_triangular_inplace(low, gam.reshape(naux, -1), True, max_memory)

    de_ao = np.zeros((3, nao))
    de_aux = np.zeros((3, naux))
    # per auxiliary function: one derivative-integral block (3 nao^2) and a contraction temporary
    max_naux = _free_words(max_memory) // (6 * nao * nao)
    for b0, b1, q0, q1 in _aux_shell_blocks(auxmol, max(max_naux, 1)):
        shls = (0, mol.nbas, 0, mol.nbas, b0, b1)
        ip1 = df.incore.aux_e2(mol, auxmol, 'int3c2e_ip1', aosym='s1', comp=3, shls_slice=shls)
        de_ao -= lib.einsum('xmnR,Rmn->xm', ip1.reshape(3, nao, nao, q1 - q0), gam[q0:q1])
        del ip1
        ip2 = df.incore.aux_e2(mol, auxmol, 'int3c2e_ip2', aosym='s1', comp=3, shls_slice=shls)
        de_aux[:, q0:q1] -= .5 * lib.einsum('xmnR,Rmn->xR', ip2.reshape(3, nao, nao, q1 - q0), gam[q0:q1])
        del ip2
    del gam
    de_aux -= 2 * lib.einsum('xRS,RS->xR', auxmol.intor('int2c2e_ip1'), gam_rs)

    aoslices = mol.aoslice_by_atom()
    auxslices = auxmol.aoslice_by_atom()
    de = np.zeros((len(atmlst), 3))
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia, 2:]
        q0, q1 = auxslices[ia, 2:]
        de[k] = de_ao[:, p0:p1].sum(axis=1) + de_aux[:, q0:q1].sum(axis=1)
    return de


def grad_elec(bse_grad, state=None, atmlst=None):
    '''Gradient of the BSE excitation energy Omega (with fixed quasiparticle corrections unless
    bse_grad.qp_response is set).

    The ground-state gradient is not included; see Gradients.kernel for the total.
    '''
    log = logger.new_logger(bse_grad)
    t0 = (logger.process_clock(), logger.perf_counter())
    mol = bse_grad.mol
    if atmlst is None:
        atmlst = range(mol.natm)
    lag, B = bse_grad.solve_lagrangian(state)
    mo_coeff = bse_grad._scf.mo_coeff
    dm_ao = mo_coeff.dot(lag['dm_relaxed']).dot(mo_coeff.T)
    wdm_ao = mo_coeff.dot(lag['wdm']).dot(mo_coeff.T)

    de = fock_deriv_contraction(bse_grad, dm_ao, atmlst)
    t0 = log.timer('BSE gradient: reference Fock derivatives', *t0)
    de += _ri_deriv_contraction(bse_grad, B, lag['g'], bse_grad.auxmol, bse_grad._low, atmlst)
    t0 = log.timer('BSE gradient: RI integral derivatives', *t0)
    if lag.get('qp_terms') is not None:
        de += lag['qp_terms']['grad_ao'](atmlst)
    s1 = rhf_grad.get_ovlp(mol)
    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia, 2:]
        de[k] -= 2 * lib.einsum('xmn,mn->x', s1[:, p0:p1], wdm_ao[p0:p1])
    return de


class Gradients(lib.StreamObject):
    '''Excited-state gradients, relaxed densities and dipole moments for pyscf.gw.bse.BSE.

    Attributes:
        state : int
            Excited state (1 = lowest root of the BSE object).  Default 1.
        auxbasis : str or dict
            Auxiliary basis of the RI integrals.  It must be the one used by the GW/BSE
            calculation; by default it is taken from gw.with_df, the mean field's with_df, or
            the default of pyscf.gw (make_auxbasis(mol, mp2fit=True)).  The excitation energy
            recomputed with these integrals is checked against the BSE object.
        cphf_max_cycle, cphf_conv_tol : Z-vector solver settings.
        amplitude_tol : float
            Largest accepted norm of the residual of the BSE eigenvalue equation.  The Lagrangian
            assumes converged amplitudes; an error is raised otherwise (set bse.residue_thresh,
            a threshold on the squared residual norm, to e.g. 1e-12).  Default 1e-6.
        energy_check_tol : float
            Largest accepted difference between the excitation energy recomputed with the RI
            integrals of `auxbasis` and the BSE value.  Default 1e-6.
        qp_response : bool
            Include the derivative of the quasiparticle corrections (Holzer Secs. 3.1-3.2;
            pyscf.grad.bse_qp).  Requires a contour-deformation GW object as `gw`: G0W0
            (pyscf.gw.gw_cd.GWCD, pyscf.gw.gw_cd_lowmem.GWCDLowMem) or evGW/evGW0
            (pyscf.gw.evgw_cd.EVGWCD, converged tightly).  Default False: the corrections
            c_p = e^QP_p - e^KS_p are kept fixed (Holzer Sec. 3.3).
    '''

    cphf_max_cycle = 50
    cphf_conv_tol = 1e-9
    energy_check_tol = 1e-6
    amplitude_tol = 1e-6
    qp_response = False

    _keys = {
        'bse', 'gw', 'state', 'auxbasis', 'mol', 'nocc', 'mo_energy', 'screening', 'atmlst', 'de',
        'cphf_max_cycle', 'cphf_conv_tol', 'energy_check_tol', 'amplitude_tol', 'auxmol', 'qp_response',
    }

    def __init__(self, bse, gw=None, state=1, auxbasis=None):
        mf = bse.mf
        if bse.nspin != 1:
            raise NotImplementedError('BSE gradients for unrestricted references')
        if getattr(mf, 'with_df', None) is not None:
            raise NotImplementedError('BSE gradients for a density-fitted mean field')
        if bse.mo_coeff.shape[-1] != mf.mo_coeff.shape[1] or bse.nmo != mf.mo_coeff.shape[1]:
            raise NotImplementedError('BSE gradients with frozen orbitals')
        if not np.allclose(bse.mo_coeff[0], mf.mo_coeff):
            raise NotImplementedError('BSE gradients require the reference orbitals (no qsGW)')
        self.verbose = bse.verbose
        self.stdout = bse.stdout
        self.max_memory = mf.max_memory
        self.mol = bse.mol
        self.bse = bse
        self.gw = gw
        self._scf = mf
        self.state = state
        self.nocc = int(bse.nocc[0])
        self.mo_energy = np.asarray(bse.mo_energy[0])
        if np.count_nonzero(self.mo_energy == 0.0) > 0:
            raise RuntimeError('Quasiparticle energies are incomplete; apply pyscf.gw.qp_shift.scissor_shift '
                               'to the GW object before building BSE.')
        self.screening = True
        if auxbasis is None:
            auxbasis = _default_auxbasis(mf, gw)
        self.auxbasis = auxbasis
        self.auxmol = None
        self._low = None
        self.atmlst = None
        self.de = None
        self._lag_cache = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s for %s ********', self.__class__, self.bse.__class__)
        log.info('state = %d  multiplicity = %s  TDA = %s', self.state, self.bse.multi, self.bse.TDA)
        log.info('auxbasis = %s', self.auxbasis)
        if self.qp_response:
            log.info('response of the quasiparticle corrections included (%s)', self.gw.__class__.__name__)
        else:
            log.info('quasiparticle corrections kept fixed')
        log.info('cphf_conv_tol = %g  cphf_max_cycle = %d', self.cphf_conv_tol, self.cphf_max_cycle)
        return self

    def _amplitudes(self, state):
        bse = self.bse
        if bse.exci is None:
            raise RuntimeError('Run the BSE calculation (bse.kernel) first.')
        if not 1 <= state <= len(bse.exci):
            raise ValueError('state %d not available (%d roots)' % (state, len(bse.exci)))
        x = np.asarray(bse.X_vec[0][state - 1])
        y = np.asarray(bse.Y_vec[0][state - 1])
        if bse.TDA:
            y = np.zeros_like(x)
        return x, y

    def solve_lagrangian(self, state=None):
        '''Build RI integrals and solve the Z-vector equation for `state`.'''
        if state is None:
            state = self.state
        key = (state, bool(self.qp_response))
        if self._lag_cache is not None and self._lag_cache[0] == key:
            return self._lag_cache[1:]
        if self.bse.multi not in ('s', 't'):
            raise RuntimeError('Run the BSE calculation (bse.kernel) first.')
        singlet = self.bse.multi == 's'
        x, y = self._amplitudes(state)
        B, self.auxmol, self._low = build_ri(self.mol, self.auxbasis, self._scf.mo_coeff, self.max_memory)
        omega = bse_energy(B, self.mo_energy, self.nocc, x, y, singlet, self.screening, self.max_memory)
        omega_ref = self.bse.exci[state - 1]
        logger.debug(self, 'Omega recomputed %.12g  BSE %.12g', omega, omega_ref)
        if abs(omega - omega_ref) > self.energy_check_tol:
            raise RuntimeError('Excitation energy %.10g recomputed with auxbasis %s differs from the BSE '
                               'value %.10g; pass the auxiliary basis of the GW calculation.'
                               % (omega, self.auxbasis, omega_ref))
        res = bse_residual(B, self.mo_energy, self.nocc, omega_ref, x, y, singlet, self.bse.TDA, self.screening,
                           self.max_memory)
        logger.debug(self, 'BSE eigenvector residual %.3g', res)
        if res > self.amplitude_tol:
            raise RuntimeError('BSE eigenvector of state %d is not converged (residual %.2g > %.2g). Gradients '
                               'and relaxed densities need tightly converged amplitudes; rerun BSE with e.g. '
                               'bse.residue_thresh = 1e-12 (a threshold on the squared residual norm).'
                               % (state, res, self.amplitude_tol))
        qp_terms = None
        if self.qp_response:
            from pyscf.grad import bse_qp
            bse_qp.check_gw(self.gw)
            qp_terms = functools.partial(bse_qp.qp_response_terms, self, B)
        lag = solve_lagrangian(self, B, x, y, singlet, qp_terms)
        self._lag_cache = (key, lag, B)
        return lag, B

    def make_rdm1(self, state=None, relaxed=True, ao_repr=True):
        '''Total (spin-summed) one-particle density matrix of the excited state.'''
        lag = self.solve_lagrangian(state)[0]
        dm = lag['dm_relaxed'] if relaxed else lag['dm_unrelaxed']
        dm = dm + np.diag(self._scf.mo_occ)
        if ao_repr:
            mo = self._scf.mo_coeff
            dm = mo.dot(dm).dot(mo.T)
        return dm

    def dip_moment(self, state=None, relaxed=True, unit='Debye', origin=None, verbose=logger.NOTE):
        '''Excited-state dipole moment (relaxed by default).'''
        dm = self.make_rdm1(state, relaxed)
        return hf.dip_moment(self.mol, dm, unit, origin=origin, verbose=verbose)

    def grad_elec(self, state=None, atmlst=None):
        return grad_elec(self, state, atmlst)

    def kernel(self, state=None, atmlst=None):
        '''Total excited-state energy gradient (ground state + BSE excitation energy).'''
        if state is None:
            state = self.state
        else:
            self.state = state
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst
        if self.verbose >= logger.INFO:
            self.dump_flags()
        mf_grad = self._scf.nuc_grad_method()
        mf_grad.verbose = 0
        de0 = mf_grad.kernel(atmlst=atmlst)
        de = de0 + self.grad_elec(state, atmlst)
        if self.mol.symmetry:
            de = rhf_grad.symmetrize(self.mol, de, atmlst)
        self.de = de
        self._finalize()
        return de

    def _finalize(self):
        if self.verbose >= logger.NOTE:
            logger.note(self, '--------- BSE gradients for state %d ----------', self.state)
            rhf_grad._write(self, self.mol, self.de, self.atmlst)
            logger.note(self, '----------------------------------------------')

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._lag_cache = None
        self.auxmol = None
        self._low = None
        return self

    def as_scanner(self, state=None, rerun_gw=True):
        '''Energy and gradient scanner for geometry optimizations.

        At every geometry the mean field and (if rerun_gw and a GW object was given) the GW
        calculation are repeated; otherwise the quasiparticle corrections of the current
        object are kept.  With rerun_gw, energies and gradients are consistent only with
        qp_response = True (contour-deformation G0W0 or evGW); otherwise the gradient omits
        the derivative of the corrections.
        '''
        return BSEGradScanner(self, state, rerun_gw)


def _default_auxbasis(mf, gw):
    with_df = getattr(gw, 'with_df', None) if gw is not None else None
    if with_df is None:
        with_df = getattr(mf, 'with_df', None)
    if with_df is not None and getattr(with_df, 'auxbasis', None) is not None:
        return with_df.auxbasis
    try:
        return df.make_auxbasis(mf.mol, mp2fit=True)
    except RuntimeError:
        return df.make_auxbasis(mf.mol, mp2fit=False)


class BSEGradScanner(Gradients, lib.GradScanner):
    def __init__(self, g, state=None, rerun_gw=True):
        self.__dict__.update(g.__dict__)
        self.base = g.bse
        if state is not None:
            self.state = state
        self.rerun_gw = rerun_gw and g.gw is not None
        self._mf_scanner = g._scf.as_scanner()
        self._qp_shift = g.mo_energy - g._scf.mo_energy

    @property
    def e_tot(self):
        return self._scf.e_tot + self.bse.exci[self.state - 1]

    def __call__(self, mol_or_geom, state=None, **kwargs):
        from pyscf.gw.bse import BSE
        from pyscf.gw.qp_shift import scissor_shift
        if isinstance(mol_or_geom, type(self.mol)):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        if state is not None:
            self.state = state
        mf_scanner = self._mf_scanner
        mf_scanner(mol)
        mf = copy.copy(mf_scanner)
        bse_old = self.bse
        if self.rerun_gw:
            gw = _rerun_gw(self.gw, mf)
            mo_energy = scissor_shift(gw)
            self.gw = gw
        else:
            gw = types.SimpleNamespace(verbose=bse_old.verbose, mol=mol, _scf=mf, nocc=bse_old.nocc[0],
                                       mo_energy=mf.mo_energy + self._qp_shift, mo_coeff=mf.mo_coeff,
                                       nmo=mf.mo_coeff.shape[1], stdout=bse_old.stdout,
                                       ao2mo=lambda mo: build_ri(mol, self.auxbasis, mo)[0])
            mo_energy = gw.mo_energy
        gw.mo_energy = mo_energy
        bse = BSE(gw)
        for key in ('TDA', 'nroot', 'trial', 'max_iter', 'max_vec', 'max_expand', 'residue_thresh',
                    'init_ntri', 'nocc_sub', 'nvir_sub', 'verbose'):
            setattr(bse, key, getattr(bse_old, key))
        bse.kernel(bse_old.multi)
        self.bse = self.base = bse
        self.mol = mol
        self._scf = mf
        self.mo_energy = np.asarray(bse.mo_energy[0])
        self.reset(mol)
        de = self.kernel(self.state, **kwargs)
        return self.e_tot, de

    @property
    def converged(self):
        return self._scf.converged


def _rerun_gw(gw_old, mf):
    '''Repeat a GW calculation with the settings of gw_old for the mean field mf.'''
    gw = gw_old.__class__(mf)
    # settings are the attributes set by the constructor, minus geometry-dependent state/results
    skip = {'mol', '_scf', 'mo_energy', 'mo_coeff', 'mo_occ', 'with_df', 'Lpq', '_nocc', '_nmo', 'nocc', 'nmo',
            'sigma', 'sigmaI', 'sigmaR', 'vk', 'vxc', 'acobj', 'ef', 'freqs', 'wts', 'orbs_frz', 'converged',
            'stdout'}
    for key in list(vars(gw)):
        if key not in skip and hasattr(gw_old, key):
            setattr(gw, key, copy.copy(getattr(gw_old, key)))
    if getattr(gw_old, 'with_df', None) is not None:
        gw.initialize_df(auxbasis=gw_old.with_df.auxbasis)
    gw.kernel()
    return gw


Grad = Gradients
