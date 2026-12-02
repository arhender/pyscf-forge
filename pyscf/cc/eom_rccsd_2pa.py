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
Two-photon absorption for closed-shell EOM-EE-CCSD singlet states in the
expectation-value formulation.

Ref: K. D. Nanda and A. I. Krylov, J. Chem. Phys. 142, 064118 (2015)

The two-photon transition moments (Eqs. 28-29 of the reference) are sum-over-
states expressions in which each sum is replaced by the resolvent of Hbar,

    M^{0<-f}_ab = -( Dt^a(0) . X^b(w_a; D(f)) + Dt^b(0) . X^a(w_b; D(f)) )
    M^{f<-0}_ab = -( Dt^b(f) . X^a(w_a; xi)   + Dt^a(f) . X^b(w_b; xi) )
    (Hbar - E_CC - w) X = D

with the right vectors D^x[R]_I = <Phi_I| exp(-T) mu^x exp(T) (r0 + R) |0> and the
left vectors Dt^x[L]_I = <0| (l0 + L) exp(-T) mu^x exp(T) |Phi_I>, I running over
the reference, singly and doubly excited determinants (Eqs. 41-42).

Each excited state f costs six linear solves for degenerate photons (twelve
otherwise): three on xi and three on D(f) per distinct frequency (the right-
response scheme of the reference, Eqs. 39 and 44).

Conventions
-----------
Amplitudes follow pyscf.cc.eom_rccsd.EOMEESinglet: r1[i,a] and r2[i,j,a,b] are the
alpha and alpha-beta spin-orbital components, as for RCCSD t1, t2 and l1, l2.
Right-type quantities (R, D, X) and left-type quantities (L, Dt) are both stored as
these components, and are contracted with the spin-summed dot product
<L|R> = 2 l1.r1 + (2 l2 - l2^T).r2.

The only property-specific ingredient is xi(T) = <Phi_I| exp(-T) mu exp(T) |0>. mu
is a one-electron operator, so exp(-T1) mu exp(T1) is a one-electron operator (the
T1-dressed mu) and the T2 series stops after one commutator in the singles and
doubles space. xi is therefore at most quadratic in T, and every derivative of xi
along an excitation operator is exact as a symmetric difference with unit step.

Density fitting
---------------
The property code uses only one-electron dipole integrals. Two-electron integrals
enter only through the CCSD, Lambda and EOM matrix-vector products of pyscf.cc, so
density-fitted CCSD works without changes:

    mycc = cc.CCSD(scf.RHF(mol).density_fit().run())   # pyscf.cc.dfccsd.RCCSD

pyscf.cc.dfccsd fits only the vvvv integrals, which it rebuilds from three-index
tensors in every matrix-vector product. The other integral blocks and the EOM
intermediates are stored as in conventional CCSD, so the O(o v^3) storage remains.
Rebuilding vvvv makes the many response solves several times slower than with
conventional CCSD. When the fitted vvvv fits in half of the free memory, make_imds
therefore stores it (cache_df_vvvv, see cache_df_vvvv()), and Lambda, the left
eigenvectors and the response equations run at the speed of conventional CCSD.
Set eom.cache_df_vvvv = False to keep the O(v^4) storage out of memory. The
ground-state CCSD solve does not go through the EOM object; to cache vvvv there
too, run mycc.kernel(eris=cache_df_vvvv(mycc, mycc.ao2mo())).

The auxiliary basis is mycc.with_df. With a density-fitted SCF, this is the SCF's
JK-fitting basis. dfccsd.RCCSD(mf) on a conventional SCF uses
df.make_auxbasis(mol, mp2fit=True) instead. To choose the basis, set
mycc.with_df = df.DF(mol, auxbasis=...) before mycc.kernel(). The MP2-fitting
(RI-C) bases are smaller and are fitted to ground-state correlation energies. For
water in cc-pVDZ, cc-pVDZ-RI gives errors of about 0.2% in the excitation
energies and up to 2% in the 2PA and 3PA strengths. With cc-pVDZ-JKFIT the errors
are about 0.01% and 0.07%. Check the fitting error against a larger auxiliary
basis.
'''

import numpy as np
import scipy.sparse.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.data import nist
from pyscf.cc import eom_rccsd, ccsd, dfccsd

# Rotational averages delta = (F dF + G dG + H dH) / 30 with dF = S_aa,bb,
# dG = S_ab,ab, dH = S_ab,ba (McClain).  Eq. 30 of Nanda & Krylov gives F, G, H =
# -1, 4, 1 (perpendicular) and -1, 3, 3 (circular), which do not vanish for a
# purely scalar transition tensor; the standard values are used here.
POLARIZATIONS = {
    'linear': (2, 2, 2),          # parallel linearly polarized photons
    'perpendicular': (-1, 4, -1),  # perpendicular linearly polarized photons
    'circular': (-2, 3, 3),       # co-propagating, same-sense circular
}


def dipole_integrals(eom):
    '''Length-gauge dipole integrals in the active MO basis of eom._cc, with the
    origin at the nuclear charge center (as in eom_rccsd.eeccsd_transition_dipole).

    Returns:
        mu : (3, nmo, nmo) array over the active (non-frozen) orbitals
        mu_core : (3,) contribution of the frozen occupied orbitals to <mu>
    '''
    mycc = eom._cc
    mol = eom.mol
    charges = mol.atom_charges()
    charge_center = np.einsum('z,zx->x', charges, mol.atom_coords()) / charges.sum()
    with mol.with_common_orig(charge_center):
        ints = mol.intor_symmetric('int1e_r', comp=3)
    mo = mycc.mo_coeff
    ints = lib.einsum('xpq,pi,qj->xij', ints, mo.conj(), mo)
    mask = mycc.get_frozen_mask()
    core = np.where(~mask & (mycc.mo_occ > 0))[0]
    mu_core = 2 * np.einsum('xii->x', ints[:, core[:, None], core])
    mu = ints[:, mask][:, :, mask]
    return mu, mu_core


def dot(l1, l2, r1, r2):
    '''Spin-summed <L|R> of singlet amplitudes (L and R as alpha and alpha-beta
    spin-orbital components).'''
    l2 = l2 * 2 - l2.transpose(0, 1, 3, 2)
    return np.dot(l1.ravel(), r1.ravel()) * 2 + np.dot(l2.ravel(), r2.ravel())


def xi(mu, t1, t2, mu_core=0.):
    r'''xi_I(T) = <Phi_I| exp(-T) mu exp(T) |0> for a spin-free one-electron
    operator mu (an nmo x nmo matrix, mu[p,q] the coefficient of p^+ q).

    Returns:
        xi0 : <0|exp(-T) mu exp(T)|0>, summed over spin
        xi1 : xi1[i,a], the alpha component
        xi2 : xi2[i,j,a,b], the alpha-beta component
    '''
    nocc = t1.shape[0]
    o, v = slice(0, nocc), slice(nocc, None)
    # T1-dressed mu: exp(-T1) mu exp(T1) = (1-tau) mu (1+tau), tau[a,i] = t1[i,a]
    tau =np.zeros_like(mu, dtype=np.result_type(mu, t1))
    tau[v, o] = t1.T
    mut = mu + mu.dot(tau) - tau.dot(mu) - tau.dot(mu).dot(tau)
    moo = mut[o, o]
    mov = mut[o, v]
    mvv = mut[v, v]

    xi0 = 2 * np.trace(moo) + mu_core
    xi1 = mut[v, o].T + lib.einsum('jb,ijab->ia', mov, t2 * 2 - t2.transpose(0, 1, 3, 2))
    xi2 = lib.einsum('ijae,be->ijab', t2, mvv)
    xi2 -= lib.einsum('imab,mj->ijab', t2, moo)
    xi2 = xi2 + xi2.transpose(1, 0, 3, 2)
    return xi0, xi1, xi2


def right_vector(mu, t1, t2, r1=None, r2=None, r0=1., mu_core=0.):
    r'''D_I = <Phi_I| exp(-T) mu exp(T) (r0 + R1 + R2) |0> (Eq. 42).

    Without r1, r2 this is the ground-state vector xi. R commutes with T, so

        D_I = r0 xi_I(T) + d/ds xi_I(T + sR)|_0 + sum_{K<I} <Phi_I|R|Phi_K> xi_K(T)

    The last sum holds the disconnected products r1 xi0, r2 xi0 and r1 xi1.

    Returns:
        d0, d1, d2 : reference, alpha and alpha-beta components
    '''
    x0, x1, x2 = xi(mu, t1, t2, mu_core)
    if r1 is None:
        return x0 * r0, x1 * r0, x2 * r0
    p0, p1, p2 = xi(mu, t1 + r1, t2 + r2, mu_core)
    m0, m1, m2 = xi(mu, t1 - r1, t2 - r2, mu_core)
    d0 = r0 * x0 + (p0 - m0) * .5
    d1 = r0 * x1 + (p1 - m1) * .5 + r1 * x0
    d2 = r0 * x2 + (p2 - m2) * .5 + r2 * x0
    d2 += lib.einsum('ia,jb->ijab', r1, x1)
    d2 += lib.einsum('ia,jb->ijab', x1, r1)
    return d0, d1, d2


def left_dot(mu, t1, t2, l0, l1, l2, x0, x1, x2, mu_core=0.):
    r'''sum_I Dt_I X_I = <0| (l0 + L) exp(-T) mu exp(T) (x0 + X1 + X2) |0> (Eq. 41
    contracted with a right-type vector X).

    With g(T) = <0|(l0 + L) exp(-T) mu exp(T)|0> = l0 xi0 + <L|xi>,

        <0|(l0+L) mubar X|0> = d/ds g(T + sX)|_0 + <0|L X mubar|0>
        <0|L X mubar|0> = <L|X> xi0 + <Y|xi>,  Y = de-excitation part of L2 X1

    as in eom_rccsd.eeccsd_trans_rdm1.
    '''
    def g(t1, t2):
        y0, y1, y2 = xi(mu, t1, t2, mu_core)
        return l0 * y0 + dot(l1, l2, y1, y2)

    xi0, xi1, _ = xi(mu, t1, t2, mu_core)
    val = x0 * g(t1, t2)
    val += (g(t1 + x1, t2 + x2) - g(t1 - x1, t2 - x2)) * .5
    val += dot(l1, l2, x1, x2) * xi0
    y1 = lib.einsum('ijab,jb->ia', l2 * 2 - l2.transpose(0, 1, 3, 2), x1)
    val += 2 * np.dot(y1.ravel(), xi1.ravel())
    return val


def _energy_derivative(eom, imds, x1, x2):
    '''eta . X = <0|Hbar X|0> with eta_I = <0|Hbar|Phi_I>. E_CC(T) = <0|Hbar|0> is
    quadratic in T, so this is its exact directional derivative.'''
    mycc = eom._cc
    t1, t2, eris = imds.t1, imds.t2, imds.eris
    return (mycc.energy(t1 + x1, t2 + x2, eris) - mycc.energy(t1 - x1, t2 - x2, eris)) * .5


def solve_response(eom, d, omega, imds=None, diag=None, conv_tol=1e-8, max_cycle=200):
    '''Solve (Hbar - E_CC - omega) X = D for X = (x0, x1, x2) (Eq. 40).

    Hbar is block upper-triangular between the reference and the singles and
    doubles. The singles and doubles block is solved by preconditioned GMRES on
    eom.matvec, then x0 = (d0 - eta . X) / (-omega) (Eq. A6).
    '''
    log = logger.new_logger(eom)
    if imds is None: imds = eom.make_imds()
    if diag is None: diag = eom.get_diag(imds)
    d0, d1, d2 = d
    b = eom.amplitudes_to_vector(d1, d2)
    size = b.size
    dtype = np.result_type(b, omega)
    A = scipy.sparse.linalg.LinearOperator(
        (size, size), matvec=lambda x: eom.matvec(x, imds) - omega * x, dtype=dtype)
    denom = diag - omega
    denom[abs(denom) < 1e-8] = 1e-8
    M = scipy.sparse.linalg.LinearOperator((size, size), matvec=lambda x: x / denom, dtype=dtype)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        x = np.zeros_like(b)
    else:
        x, info = scipy.sparse.linalg.gmres(A, b, x0=b / denom, rtol=conv_tol, atol=0.,
                                            restart=min(size, 50), maxiter=max_cycle, M=M)
        res = np.linalg.norm(A.matvec(x) - b) / bnorm
        if info != 0 or res > conv_tol * 10:
            log.warn('EOM-CCSD response equation at omega=%.6f not converged: '
                     'relative residual %.2e', omega, res)
        else:
            log.debug('EOM-CCSD response at omega=%.6f: relative residual %.2e', omega, res)
    x1, x2 = eom.vector_to_amplitudes(x)
    x0 = (d0 - _energy_derivative(eom, imds, x1, x2)) / (-omega)
    return x0, x1, x2


def r0_of(eom, imds, r1, r2, omega):
    '''Reference component of a right eigenvector, r0 = eta . R / Omega (Eq. 12
    with the block structure of Eq. 11).'''
    return _energy_derivative(eom, imds, r1, r2) / omega


def tpa_moments(eom, f, freqs, imds=None, diag=None, mu=None, mu_core=None,
                conv_tol=1e-8, max_cycle=200):
    '''Two-photon transition moments of EOM-EE-CCSD singlet state f (Eqs. 39, 44)

        M^{0<-f}_ab = -( Dt^a(0) . X^b(w_a; D(f)) + Dt^b(0) . X^a(w_b; D(f)) )
        M^{f<-0}_ab = -( Dt^b(f) . X^a(w_a; xi)   + Dt^a(f) . X^b(w_b; xi) )

    Args:
        f : index of the state in eom.e, eom.v and eom.v_left
        freqs : (w_a, w_b) with w_a + w_b = eom.e[f]

    Returns:
        m_0f, m_f0 : (3, 3) arrays; index a belongs to the photon at w_a
    '''
    mycc = eom._cc
    if imds is None: imds = eom.make_imds()
    if diag is None: diag = eom.get_diag(imds)
    if mu is None: mu, mu_core = dipole_integrals(eom)
    t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
    r1, r2 = eom.vector_to_amplitudes(np.atleast_2d(eom.v)[f])
    m1, m2 = eom.vector_to_amplitudes(eom.v_left[f])
    r0 = r0_of(eom, imds, r1, r2, np.atleast_1d(eom.e)[f])
    kw = dict(imds=imds, diag=diag, conv_tol=conv_tol, max_cycle=max_cycle)

    ws = list(dict.fromkeys(float(w) for w in freqs))
    # x[w][c] solves on the ground-state xi^c, y[w][c] on D^c(f)
    x = {w: [solve_response(eom, right_vector(mu[c], t1, t2, mu_core=mu_core[c]), w, **kw)
             for c in range(3)] for w in ws}
    y = {w: [solve_response(eom, right_vector(mu[c], t1, t2, r1, r2, r0, mu_core[c]), w, **kw)
             for c in range(3)] for w in ws}

    def ground(a, v):
        return left_dot(mu[a], t1, t2, 1., l1, l2, *v, mu_core=mu_core[a])

    def state(a, v):
        return left_dot(mu[a], t1, t2, 0., m1, m2, *v, mu_core=mu_core[a])

    wa, wb = (float(w) for w in freqs)
    m_0f = np.empty((3, 3))
    m_f0 = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            m_0f[a, b] = -(ground(a, y[wa][b]) + ground(b, y[wb][a]))
            m_f0[a, b] = -(state(b, x[wa][a]) + state(a, x[wb][b]))
    return m_0f, m_f0


def tpa_strength(m_0f, m_f0, polarization='linear'):
    '''Rotationally averaged two-photon transition strength (a.u., Eqs. 30-31),
    S_ab,cd = M^{0<-f}_ab M^{f<-0}_cd.'''
    F, G, H = POLARIZATIONS[polarization]
    m_0f = np.asarray(m_0f)
    m_f0 = np.asarray(m_f0)
    dF = np.einsum('...aa,...bb->...', m_0f, m_f0)
    dG = np.einsum('...ab,...ab->...', m_0f, m_f0)
    dH = np.einsum('...ab,...ba->...', m_0f, m_f0)
    return (F * dF + G * dG + H * dH) / 30.


def cross_section_gm(delta, omega, gamma=0.1 / nist.HARTREE2EV):
    '''Macroscopic 2PA cross section in GM (1e-50 cm^4 s / photon), Eq. 32,

        sigma = 4 pi^2 alpha a0^5 w^2 delta / (c Gamma)

    for a Lorentzian line of half width Gamma at its maximum. omega is the photon
    energy (half the excitation energy for degenerate photons) and Gamma the
    broadening (default 0.1 eV), both in Hartree; delta is in a.u.
    '''
    a0 = nist.BOHR_SI * 100
    c = nist.LIGHT_SPEED_SI * 100
    return 4 * np.pi**2 * nist.ALPHA * a0**5 * omega**2 * delta / (c * gamma) * 1e50


def _resolve_frequencies(exci, frequencies, tol=1e-6):
    '''Photon frequency pairs (w_a, w_b) with w_a + w_b = Omega for each state.
    None means degenerate photons; a pair may contain one None, which is then
    fixed by the excitation energy; a list holds one pair per state.'''
    exci = np.asarray(exci)
    if frequencies is None:
        return np.repeat(exci[:, None] / 2, 2, axis=1)
    if len(frequencies) == 2 and all(w is None or np.ndim(w) == 0 for w in frequencies):
        frequencies = [frequencies] * len(exci)
    if len(frequencies) != len(exci):
        raise ValueError('frequencies must be None, a pair or one pair per state')
    out = np.empty((len(exci), 2))
    for k, ((wa, wb), e) in enumerate(zip(frequencies, exci)):
        if wa is None and wb is None:
            wa = wb = e / 2
        elif wa is None:
            wa = e - wb
        elif wb is None:
            wb = e - wa
        elif abs(wa + wb - e) > tol:
            raise ValueError('Photon frequencies %.8f + %.8f do not sum to the excitation '
                             'energy %.8f' % (wa, wb, e))
        out[k] = wa, wb
    return out


def two_photon_absorption(eom, nstates=None, states=None, frequencies=None, gamma=0.1 / nist.HARTREE2EV):
    '''Two-photon absorption from the ground state to EOM-EE-CCSD singlet states.

    Args:
        nstates : number of roots to compute if eom has not been run
        states : indices (0-based) of the roots in eom.e to evaluate (default all)
        frequencies : None (degenerate photons, the default), a pair (w_a, w_b)
            in Hartree where one entry may be None, or one pair per state
        gamma : Lorentzian broadening in Hartree for the cross section (0.1 eV)

    Returns:
        exci : excitation energies of the evaluated states
        m_0f, m_f0 : (n, 3, 3) left and right two-photon transition moments
        delta : dict of rotationally averaged strengths (a.u.) per polarization
        sigma : dict of cross sections (GM) per polarization
    '''
    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.new_logger(eom)
    mycc = eom._cc
    if eom.e is None:
        eom.kernel(nroots=nstates or 1)
    # the same integrals (with the fitted vvvv stored, for DF) for Lambda, the left
    # eigenvectors and the response equations
    imds = eom.make_imds()
    if mycc.l1 is None or mycc.l2 is None:
        mycc.solve_lambda(eris=imds.eris)
    if eom.v_left is None:
        eom.v_left = eom.eeccsd_left_eigenvectors(imds)
    e = np.atleast_1d(eom.e)
    if states is None:
        states = range(e.size)
    states = list(states)
    freqs = _resolve_frequencies(e[states], frequencies)

    diag = eom.get_diag(imds)
    mu, mu_core = dipole_integrals(eom)
    m_0f = np.empty((len(states), 3, 3))
    m_f0 = np.empty((len(states), 3, 3))
    for k, f in enumerate(states):
        for w in freqs[k]:
            if np.any(abs(abs(w) - e) < 1e-3):
                log.warn('Photon frequency %.6f is (near-)resonant with an excited state; '
                         'the 2PA moments of state %d may be unreliable.', w, f + 1)
        m_0f[k], m_f0[k] = tpa_moments(eom, f, freqs[k], imds, diag, mu, mu_core,
                                       conv_tol=eom.tpa_conv_tol, max_cycle=eom.tpa_max_cycle)
        log.timer_debug1('2PA moments of state %d' % (f + 1), *cput0)

    delta = {p: tpa_strength(m_0f, m_f0, p) for p in POLARIZATIONS}
    # Eq. 32 uses w^2 = w_a w_b
    sigma = {p: cross_section_gm(d, np.sqrt(freqs.prod(axis=1)), gamma) for p, d in delta.items()}
    eom.tpa_moments = (m_0f, m_f0)
    eom.tpa_strength = delta
    eom.tpa_cross_section = sigma
    eom.tpa_frequencies = freqs

    log.note('EOM-EE-CCSD two-photon absorption (expectation value)')
    log.note('  state   Omega (eV)   w_a (eV)   w_b (eV)   delta_lin (a.u.)   delta_circ (a.u.)   sigma_lin (GM)')
    for k, f in enumerate(states):
        log.note('  %5d  %10.4f  %9.4f  %9.4f  %16.6e  %16.6e  %14.4e', f + 1, e[f] * nist.HARTREE2EV,
                 freqs[k, 0] * nist.HARTREE2EV, freqs[k, 1] * nist.HARTREE2EV,
                 delta['linear'][k], delta['circular'][k], sigma['linear'][k])
    log.timer('EOM-EE-CCSD two-photon absorption', *cput0)
    return e[states], m_0f, m_f0, delta, sigma


class _DFERIsWithVVVV(dfccsd._ChemistsERIs):
    '''Density-fitted CCSD integrals with the fitted vvvv stored in memory (4-fold
    packed, as in conventional CCSD). The vvvv contractions use the stored block
    instead of rebuilding it from vvL on every call.'''
    def _contract_vvvv_t2(self, mycc, t2, direct=False, out=None, verbose=None):
        assert not direct
        return ccsd._ChemistsERIs._contract_vvvv_t2(self, mycc, t2, False, out, verbose)


def cache_df_vvvv(mycc, eris, max_memory=None):
    '''Density-fitted integrals (eris.vvvv is None, eris.vvL present) with the fitted
    vvvv = vvL vvL^T stored, if it fits in half of the free memory. Other integrals
    are returned unchanged. The input object is not modified.'''
    if eris.vvvv is not None or getattr(eris, 'vvL', None) is None:
        return eris
    log = logger.new_logger(mycc)
    nvir_pair, naux = eris.vvL.shape
    need = (nvir_pair**2 + nvir_pair * naux) * 8e-6
    if max_memory is None:
        max_memory = mycc.max_memory - lib.current_memory()[0]
    if need > max_memory * .5:
        log.info('Fitted vvvv (%.0f MB) not stored; rebuilt from vvL in each contraction', need)
        return eris
    cached = _DFERIsWithVVVV.__new__(_DFERIsWithVVVV)
    cached.__dict__.update(eris.__dict__)
    vvL = np.asarray(eris.vvL)
    cached.vvvv = lib.ddot(vvL, vvL.T)
    log.debug('Fitted vvvv (%.0f MB) stored in memory', need)
    return cached


class EOMEESinglet2PA(eom_rccsd.EOMEESinglet):
    '''EOM-EE-CCSD singlet states with two-photon absorption

    Attributes:
        tpa_conv_tol : relative residual of the response equations (1e-8)
        tpa_max_cycle : maximum GMRES restarts per response equation (200)
        cache_df_vvvv : for density-fitted CCSD, store the fitted vvvv in memory when
            it fits in half of the free memory, instead of rebuilding it in every
            matrix-vector product (True)
    '''
    _keys = {'tpa_conv_tol', 'tpa_max_cycle', 'tpa_moments', 'tpa_strength',
             'tpa_cross_section', 'tpa_frequencies', 'cache_df_vvvv'}

    def __init__(self, cc):
        eom_rccsd.EOMEESinglet.__init__(self, cc)
        self.tpa_conv_tol = 1e-8
        self.tpa_max_cycle = 200
        self.cache_df_vvvv = True
        self.tpa_moments = None
        self.tpa_strength = None
        self.tpa_cross_section = None
        self.tpa_frequencies = None

    def make_imds(self, eris=None):
        if eris is None: eris = self._cc.ao2mo()
        if self.cache_df_vvvv:
            eris = cache_df_vvvv(self._cc, eris)
        return eom_rccsd.EOMEESinglet.make_imds(self, eris)

    def get_diag(self, imds=None):
        '''Diagonal of Hbar, the preconditioner of the Davidson and GMRES solvers.

        Unlike eom_rccsd.EOMEESinglet.get_diag, this reuses imds, and it includes the
        (aa|bb) term of the doubles diagonal for density-fitted integrals
        (pyscf.cc.dfccsd), where eris.vvvv is None and eeccsd_diag omits it.
        '''
        if imds is None: imds = self.make_imds()
        diag = eom_rccsd.eeccsd_diag(self, imds)[0]
        eris = imds.eris
        if eris.vvvv is None and getattr(eris, 'vvL', None) is not None:
            nvir = imds.t1.shape[1]
            # rows (aa|L) of the lower-triangular packed (ab|L)
            idx = np.arange(nvir) * (np.arange(nvir) + 3) // 2
            vdiag = np.asarray(eris.vvL[idx])
            d1, d2 = self.vector_to_amplitudes(diag)
            d2 += vdiag.dot(vdiag.T)
            diag = self.amplitudes_to_vector(d1, d2)
        return diag

    two_photon_absorption = two_photon_absorption
