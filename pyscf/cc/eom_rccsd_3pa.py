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
Three-photon absorption for closed-shell EOM-EE-CCSD singlet states in the
expectation-value formulation.

Refs:
    K. D. Nanda and A. I. Krylov, J. Chem. Phys. 142, 064118 (2015)
    P. Cronstrand, B. Jansik, D. Jonsson, Y. Luo and H. Agren, J. Chem. Phys.
    121, 9239 (2004)
    W. M. McClain, J. Chem. Phys. 55, 2789 (1971)

This extends the two-photon scheme of Nanda and Krylov (see eom_rccsd_2pa) to third
order. For photons with w_a + w_b + w_c = Omega_f, the sum-over-states transition
moments are

    M^{f<-0}_abc = sum_P sum_mn <f|mu^c|n><n|mu^b|m><m|mu^a|0> / ((Omega_n - w_a - w_b)(Omega_m - w_a))
    M^{0<-f}_abc = sum_P sum_mn <0|mu^a|m><m|mu^b|n><n|mu^c|f> / ((Omega_m - w_a)(Omega_n - w_a - w_b))

where sum_P runs over the six permutations of (a, w_a), (b, w_b), (c, w_c). The
overall sign is a convention; only the products M^{0<-f} M^{f<-0} are observable.
With EOM-CCSD states, each sum over intermediate states (the CCSD ground state
included) is the resolvent R(w) = (Hbar - E_CC - w)^{-1} in the space of the
reference, singles and doubles, so that

    M^{f<-0}_abc = sum_P <L_f| mubar^c R(w_a + w_b) mubar^b R(w_a) mubar^a |0>
    M^{0<-f}_abc = sum_P <0|(1 + Lambda) mubar^a R(w_a) mubar^b R(w_a + w_b) mubar^c |R_f>

mubar^b between the resolvents is projected on the singles and doubles, which is
the EOM-CCSD truncation of the sum over states. Two schemes evaluate these
expressions; they agree to the tolerance of the linear solvers.

'mixed' (default): first-order right responses X^a(w) = R(w) xi^a and
    Y^c_f(w') = R(w') D^c(f) are contracted through mubar^b with first-order left
    responses Xt^a(w) = Dt^a(0) R(w) and Yt^c_f(w') = Dt^c(f) R(w'):

        M^{f<-0}_abc = sum_P <Yt^c_f(w_a + w_b)| mubar^b |X^a(w_a)>
        M^{0<-f}_abc = sum_P <Xt^a(w_a)| mubar^b |Y^c_f(w_a + w_b)>

    12 linear solves per state for degenerate photons, 36 otherwise.

'right': right-hand solves only. The second-order responses
    R(w_a + w_b) mubar^b X^a(w_a) and R(w_a) mubar^b Y^c_f(w_a + w_b) are solved for
    explicitly. 18 linear solves per state for degenerate photons, 72 otherwise.

Conventions are those of eom_rccsd_2pa: right-type vectors (x0, X1, X2) and
left-type vectors (y0, Y1, Y2) are stored as the reference component and the alpha
and alpha-beta spin-orbital amplitudes, and are contracted with the spin-summed
<Y|X> = y0 x0 + 2 Y1.X1 + (2 Y2 - Y2^T).X2.

Density-fitted CCSD (pyscf.cc.dfccsd.RCCSD) works as described in eom_rccsd_2pa,
including the choice of auxiliary basis. eta_vector also reads eris.ovov, which
the density-fitted integrals store in full.
'''

import itertools
import numpy as np
import scipy.sparse.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.data import nist
from pyscf.cc import eom_rccsd_2pa
from pyscf.cc.eom_rccsd_2pa import (dipole_integrals, dot, xi, right_vector, left_dot,
                                    solve_response, r0_of)


def bra_ket(bra, ket):
    '''<Y|X> of a left-type vector (y0, Y1, Y2) and a right-type vector (x0, X1, X2).'''
    return bra[0] * ket[0] + dot(bra[1], bra[2], ket[1], ket[2])


def _to_left(g1, g2):
    '''Left-type amplitudes (Y1, Y2) with <Y|X> = g1.X1 + g2.X2 for every X with the
    pair symmetry X2[i,j,a,b] = X2[j,i,b,a].'''
    g2 = (g2 + g2.transpose(1, 0, 3, 2)) * .5
    return g1 * .5, (g2 * 2 + g2.transpose(0, 1, 3, 2)) / 3


def _xi_gradient(mu, t1, t2, l0, l1, l2):
    '''Gradient of g(T) = l0 xi0(T) + <L|xi(T)> with respect to the elements of t1
    and t2, for xi of eom_rccsd_2pa.xi (the adjoint of that function).'''
    nocc = t1.shape[0]
    o, v = slice(0, nocc), slice(nocc, None)
    tau = np.zeros_like(mu, dtype=np.result_type(mu, t1))
    tau[v, o] = t1.T
    mut = mu + mu.dot(tau) - tau.dot(mu) - tau.dot(mu).dot(tau)
    moo, mov, mvv = mut[o, o], mut[o, v], mut[v, v]
    t2x = t2 * 2 - t2.transpose(0, 1, 3, 2)

    c1 = l1 * 2
    c2 = l2 * 2 - l2.transpose(0, 1, 3, 2)
    c2 = c2 + c2.transpose(1, 0, 3, 2)
    gmut = np.zeros_like(mut)
    # xi0 = 2 tr(moo)
    gmut[o, o] += 2 * l0 * np.eye(nocc)
    # xi1 = mut[v,o]^T + mov . (2 t2 - t2^T)
    gmut[v, o] += c1.T
    gmut[o, v] += lib.einsum('ia,ijab->jb', c1, t2x)
    gt2x = lib.einsum('ia,jb->ijab', c1, mov)
    g2 = gt2x * 2 - gt2x.transpose(0, 1, 3, 2)
    # xi2 = P + P^T with P = t2 . mvv - moo . t2
    g2 += lib.einsum('ijab,be->ijae', c2, mvv)
    g2 -= lib.einsum('ijab,mj->imab', c2, moo)
    gmut[v, v] += lib.einsum('ijab,ijae->be', c2, t2)
    gmut[o, o] -= lib.einsum('ijab,imab->mj', c2, t2)
    # mut = mu + mu tau - tau mu - tau mu tau
    gtau = (mu.T.dot(gmut) - gmut.dot(mu.T)
            - gmut.dot(mu.dot(tau).T) - tau.dot(mu).T.dot(gmut))
    return gtau[v, o].T, g2


def left_vector(mu, t1, t2, l0, l1, l2, mu_core=0.):
    r'''Dt_I = <0| (l0 + L) exp(-T) mu exp(T) |Phi_I> as a left-type vector (Eq. 41 of
    Nanda and Krylov), so that bra_ket(Dt, X) = eom_rccsd_2pa.left_dot(..., X).

    With g(T) = l0 xi0(T) + <L|xi(T)>, the connected part is the gradient of g, and
    the disconnected part <0|L X mubar|0> = <L|X> xi0 + <Y|xi> (Y the de-excitation
    part of L2 X1) is transposed term by term.

    Returns:
        d0, d1, d2 : reference, alpha and alpha-beta components
    '''
    xi0, xi1, xi2 = xi(mu, t1, t2, mu_core)
    d0 = l0 * xi0 + dot(l1, l2, xi1, xi2)
    d1, d2 = _to_left(*_xi_gradient(mu, t1, t2, l0, l1, l2))
    d1 = d1 + xi0 * l1
    d2 = d2 + xi0 * l2
    d1 += lib.einsum('ia,ijab->jb', xi1, l2 * 2 - l2.transpose(0, 1, 3, 2))
    return d0, d1, d2


def eta_vector(eom, imds):
    '''eta_I = <0|Hbar|Phi_I> as left-type amplitudes, the gradient of the closed-shell
    CCSD energy E = 2 f.t1 + (2 (ia|jb) - (ib|ja)) (t2 + t1 t1).'''
    t1, eris = imds.t1, imds.eris
    nocc = t1.shape[0]
    fov = eris.fock[:nocc, nocc:]
    ovov = np.asarray(eris.ovov)
    w = np.einsum('iajb->ijab', ovov) * 2 - np.einsum('ibja->ijab', ovov)
    g1 = fov * 2 + lib.einsum('ijab,jb->ia', w, t1) * 2
    return _to_left(g1, w)


def _gmres(eom, op, b, omega, diag, conv_tol, max_cycle, side):
    log = logger.new_logger(eom)
    size = b.size
    dtype = np.result_type(b, omega)
    A = scipy.sparse.linalg.LinearOperator((size, size), matvec=lambda x: op(x) - omega * x,
                                           dtype=dtype)
    denom = diag - omega
    denom[abs(denom) < 1e-8] = 1e-8
    M = scipy.sparse.linalg.LinearOperator((size, size), matvec=lambda x: x / denom, dtype=dtype)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return np.zeros_like(b)
    x, info = scipy.sparse.linalg.gmres(A, b, x0=b / denom, rtol=conv_tol, atol=0.,
                                        restart=min(size, 50), maxiter=max_cycle, M=M)
    res = np.linalg.norm(A.matvec(x) - b) / bnorm
    if info != 0 or res > conv_tol * 10:
        log.warn('EOM-CCSD %s response equation at omega=%.6f not converged: '
                 'relative residual %.2e', side, omega, res)
    else:
        log.debug('EOM-CCSD %s response at omega=%.6f: relative residual %.2e', side, omega, res)
    return x


def solve_left_response(eom, dt, omega, imds=None, diag=None, eta=None,
                        conv_tol=1e-8, max_cycle=200):
    '''Solve Y (Hbar - E_CC - omega) = Dt for the left-type Y = (y0, Y1, Y2).

    With the block structure Hbar - E_CC = [[0, eta], [0, A]],

        y0 = -dt0 / omega,    Y (A - omega) = Dt_SD - y0 eta

    and the singles and doubles block is solved by preconditioned GMRES on
    eom.l_matvec.
    '''
    if imds is None: imds = eom.make_imds()
    if diag is None: diag = eom.get_diag(imds)
    if eta is None: eta = eta_vector(eom, imds)
    d0, d1, d2 = dt
    y0 = d0 / (-omega)
    b = eom.amplitudes_to_vector(d1 - y0 * eta[0], d2 - y0 * eta[1])
    y = _gmres(eom, lambda x: eom.l_matvec(x, imds, diag), b, omega, diag,
               conv_tol, max_cycle, 'left')
    y1, y2 = eom.vector_to_amplitudes(y)
    return y0, y1, y2


def _add(u, v):
    return tuple(a + b for a, b in zip(u, v))


def tpa3_moments(eom, f, freqs, imds=None, diag=None, mu=None, mu_core=None, scheme='mixed',
                 conv_tol=1e-8, max_cycle=200):
    '''Three-photon transition moments of EOM-EE-CCSD singlet state f.

    Args:
        f : index of the state in eom.e, eom.v and eom.v_left
        freqs : (w_a, w_b, w_c) with w_a + w_b + w_c = eom.e[f]
        scheme : 'mixed' (left and right first-order responses) or 'right'
            (right-hand solves only)

    Returns:
        m_0f, m_f0 : (3, 3, 3) arrays; index a belongs to the photon at w_a, b to
        w_b and c to w_c
    '''
    if scheme not in ('mixed', 'right'):
        raise ValueError("scheme must be 'mixed' or 'right'")
    mycc = eom._cc
    if imds is None: imds = eom.make_imds()
    if diag is None: diag = eom.get_diag(imds)
    if mu is None: mu, mu_core = dipole_integrals(eom)
    t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
    r1, r2 = eom.vector_to_amplitudes(np.atleast_2d(eom.v)[f])
    m1, m2 = eom.vector_to_amplitudes(eom.v_left[f])
    omega_f = np.atleast_1d(eom.e)[f]
    r0 = r0_of(eom, imds, r1, r2, omega_f)
    kw = dict(imds=imds, diag=diag, conv_tol=conv_tol, max_cycle=max_cycle)
    ws = [float(w) for w in freqs]
    # w_a + w_b of the pair that leaves photon r last (w_ab[r] = Omega_f - w_r)
    w_pair = [omega_f - w for w in ws]

    def unique(seq):
        return list(dict.fromkeys(seq))

    def mubar(a, v):
        '''P_SD mubar^a acting on the right-type vector v = (x0, X1, X2)'''
        return right_vector(mu[a], t1, t2, v[1], v[2], v[0], mu_core[a])

    # first-order right responses on the ground state (x) and on state f (y)
    x = {w: [solve_response(eom, right_vector(mu[a], t1, t2, mu_core=mu_core[a]), w, **kw)
             for a in range(3)] for w in unique(ws)}
    y = {w: [solve_response(eom, right_vector(mu[c], t1, t2, r1, r2, r0, mu_core[c]), w, **kw)
             for c in range(3)] for w in unique(w_pair)}

    m_0f = np.zeros((3, 3, 3))
    m_f0 = np.zeros((3, 3, 3))
    if scheme == 'mixed':
        eta = eta_vector(eom, imds)
        ground = [left_vector(mu[a], t1, t2, 1., l1, l2, mu_core[a]) for a in range(3)]
        state = [left_vector(mu[c], t1, t2, 0., m1, m2, mu_core[c]) for c in range(3)]
        xt = {w: [solve_left_response(eom, ground[a], w, eta=eta, **kw) for a in range(3)]
              for w in unique(ws)}
        yt = {w: [solve_left_response(eom, state[c], w, eta=eta, **kw) for c in range(3)]
              for w in unique(w_pair)}
        bx = {}
        by = {}
        for idx in itertools.product(range(3), repeat=3):
            for p1, p2, p3 in itertools.permutations(range(3)):
                i1, i2, i3 = idx[p1], idx[p2], idx[p3]
                key = (ws[p1], i1, i2)
                if key not in bx:
                    bx[key] = mubar(i2, x[ws[p1]][i1])
                m_f0[idx] += bra_ket(yt[w_pair[p3]][i3], bx[key])
                key = (w_pair[p3], i3, i2)
                if key not in by:
                    by[key] = mubar(i2, y[w_pair[p3]][i3])
                m_0f[idx] += bra_ket(xt[ws[p1]][i1], by[key])
    else:
        # second-order responses, symmetrized over the order of the inner pair:
        # zx[(w_p, i), (w_q, j)] = R(w_p + w_q) (mubar^j X^i(w_p) + mubar^i X^j(w_q))
        # zy[(w_p, i), (w_q, j)] = R(Omega - w_p - w_q)
        #                          (mubar^i Y^j(Omega - w_q) + mubar^j Y^i(Omega - w_p))
        zx = {}
        zy = {}
        for idx in itertools.product(range(3), repeat=3):
            for r in range(3):
                p, q = [k for k in range(3) if k != r]
                key = tuple(sorted([(ws[p], idx[p]), (ws[q], idx[q])]))
                if key not in zx:
                    (wp, i), (wq, j) = key
                    src = _add(mubar(j, x[wp][i]), mubar(i, x[wq][j]))
                    zx[key] = solve_response(eom, src, wp + wq, **kw)
                    src = _add(mubar(i, y[omega_f - wq][j]), mubar(j, y[omega_f - wp][i]))
                    zy[key] = solve_response(eom, src, omega_f - wp - wq, **kw)
                # photon r absorbed last (f <- 0) or emitted first from f (0 <- f)
                m_f0[idx] += left_dot(mu[idx[r]], t1, t2, 0., m1, m2, *zx[key],
                                      mu_core=mu_core[idx[r]])
                m_0f[idx] += left_dot(mu[idx[r]], t1, t2, 1., l1, l2, *zy[key],
                                      mu_core=mu_core[idx[r]])
    return m_0f, m_f0


def _pairings(items):
    '''All partitions of items (even length) into unordered pairs.'''
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        rest = items[1:k] + items[k+1:]
        for p in _pairings(rest):
            yield [(first, items[k])] + p


def tpa3_strength(m_0f, m_f0):
    '''Rotationally averaged three-photon transition strength (a.u.) for parallel
    linearly polarized photons (McClain),

        delta = < (e.M^{0<-f}.e e) (e.M^{f<-0}.e e) > = 1/105 sum_pairings S_ijk,lmn

    with S_ijk,lmn = M^{0<-f}_ijk M^{f<-0}_lmn and the sum over the 15 ways to pair
    the six indices. For fully symmetric tensors this is (3 F + 2 G) / 35 with
    F = sum_j (sum_i M^{0<-f}_iij)(sum_k M^{f<-0}_kkj), G = sum_ijk M^{0<-f}_ijk M^{f<-0}_ijk.
    '''
    m_0f = np.asarray(m_0f)
    m_f0 = np.asarray(m_f0)
    total = 0
    for match in _pairings(list(range(6))):
        sub = [''] * 6
        for c, (u, v) in zip('ijk', match):
            sub[u] = sub[v] = c
        total = total + np.einsum('...%s,...%s->...' % (''.join(sub[:3]), ''.join(sub[3:])),
                                  m_0f, m_f0)
    return total / 105.


def cross_section_3pa(delta, omega3, gamma=0.1 / nist.HARTREE2EV):
    '''Macroscopic 3PA cross section in cm^6 s^2 per photon^2,

        sigma = 4 pi^3 alpha a0^8 w^3 g(w) delta / (3 c^2),   g = 1 / (pi Gamma)

    the three-photon analogue of eom_rccsd_2pa.cross_section_gm (Eq. 32 of Nanda and
    Krylov), with g(w) the peak value of a normalized Lorentzian of half width Gamma
    (cf. Eq. 5 of Cronstrand et al.). omega3 is the product w_a w_b w_c of the photon
    energies and gamma the broadening, both in Hartree; delta is in a.u. Prefactor
    conventions for 3PA cross sections differ in the literature by factors of pi;
    compare delta when comparing with other work.
    '''
    a0 = nist.BOHR_SI * 100
    c = nist.LIGHT_SPEED_SI * 100
    return 4 * np.pi**2 * nist.ALPHA * a0**8 * omega3 * delta / (3 * c**2 * gamma)


def _resolve_frequencies(exci, frequencies, tol=1e-6):
    '''Photon frequency triples (w_a, w_b, w_c) with w_a + w_b + w_c = Omega for each
    state. None means degenerate photons; a triple may contain Nones, which then share
    equally what the resonance condition leaves; a list holds one triple per state.'''
    exci = np.asarray(exci)
    if frequencies is None:
        return np.repeat(exci[:, None] / 3, 3, axis=1)
    if len(frequencies) == 3 and all(w is None or np.ndim(w) == 0 for w in frequencies):
        frequencies = [frequencies] * len(exci)
    if len(frequencies) != len(exci):
        raise ValueError('frequencies must be None, a triple or one triple per state')
    out = np.empty((len(exci), 3))
    for k, (ws, e) in enumerate(zip(frequencies, exci)):
        if ws is None:
            ws = (None,) * 3
        if len(ws) != 3:
            raise ValueError('frequencies must be None, a triple or one triple per state')
        fixed = sum(w for w in ws if w is not None)
        nfree = sum(w is None for w in ws)
        if nfree:
            rest = (e - fixed) / nfree
            ws = [rest if w is None else w for w in ws]
        elif abs(fixed - e) > tol:
            raise ValueError('Photon frequencies %s do not sum to the excitation energy %.8f'
                             % (', '.join('%.8f' % w for w in ws), e))
        out[k] = ws
    if np.any(abs(out) < 1e-6):
        raise ValueError('Photon frequencies must be non-zero')
    return out


def three_photon_absorption(eom, nstates=None, states=None, frequencies=None,
                            gamma=0.1 / nist.HARTREE2EV, scheme=None):
    '''Three-photon absorption from the ground state to EOM-EE-CCSD singlet states.

    Args:
        nstates : number of roots to compute if eom has not been run
        states : indices (0-based) of the roots in eom.e to evaluate (default all)
        frequencies : None (degenerate photons, the default), a triple (w_a, w_b, w_c)
            in Hartree where entries may be None, or one triple per state
        gamma : Lorentzian broadening in Hartree for the cross section (0.1 eV)
        scheme : 'mixed' or 'right' (default eom.tpa3_scheme)

    Returns:
        exci : excitation energies of the evaluated states
        m_0f, m_f0 : (n, 3, 3, 3) left and right three-photon transition moments
        delta : {'linear': strengths (a.u.)} for parallel linearly polarized photons
        sigma : {'linear': cross sections (cm^6 s^2)}
    '''
    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.new_logger(eom)
    mycc = eom._cc
    if scheme is None:
        scheme = getattr(eom, 'tpa3_scheme', 'mixed')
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
    conv_tol = getattr(eom, 'tpa_conv_tol', 1e-8)
    max_cycle = getattr(eom, 'tpa_max_cycle', 200)
    m_0f = np.empty((len(states), 3, 3, 3))
    m_f0 = np.empty((len(states), 3, 3, 3))
    for k, f in enumerate(states):
        ws = list(freqs[k]) + [e[f] - w for w in freqs[k]]
        for w in ws:
            if np.any(abs(abs(w) - e) < 1e-3):
                log.warn('Photon frequency (or sum of two) %.6f is (near-)resonant with an '
                         'excited state; the 3PA moments of state %d may be unreliable.', w, f + 1)
        m_0f[k], m_f0[k] = tpa3_moments(eom, f, freqs[k], imds, diag, mu, mu_core, scheme=scheme,
                                        conv_tol=conv_tol, max_cycle=max_cycle)
        log.timer_debug1('3PA moments of state %d' % (f + 1), *cput0)

    delta = {'linear': tpa3_strength(m_0f, m_f0)}
    sigma = {'linear': cross_section_3pa(delta['linear'], freqs.prod(axis=1), gamma)}
    eom.tpa3_moments = (m_0f, m_f0)
    eom.tpa3_strength = delta
    eom.tpa3_cross_section = sigma
    eom.tpa3_frequencies = freqs

    log.note('EOM-EE-CCSD three-photon absorption (expectation value, %s scheme)', scheme)
    log.note('  state   Omega (eV)   w_a (eV)   w_b (eV)   w_c (eV)   delta_lin (a.u.)   '
             'sigma_lin (cm^6 s^2)')
    for k, f in enumerate(states):
        log.note('  %5d  %10.4f  %9.4f  %9.4f  %9.4f  %16.6e  %16.4e', f + 1,
                 e[f] * nist.HARTREE2EV, *(freqs[k] * nist.HARTREE2EV),
                 delta['linear'][k], sigma['linear'][k])
    log.timer('EOM-EE-CCSD three-photon absorption', *cput0)
    return e[states], m_0f, m_f0, delta, sigma


class EOMEESinglet3PA(eom_rccsd_2pa.EOMEESinglet2PA):
    '''EOM-CCSD singlet states with two- and three-photon absorption

    Attributes:
        tpa3_scheme : 'mixed' (default) or 'right', see the module docstring
        tpa_conv_tol : relative residual of the response equations (1e-8)
        tpa_max_cycle : maximum GMRES restarts per response equation (200)
    '''
    _keys = eom_rccsd_2pa.EOMEESinglet2PA._keys | {
        'tpa3_scheme', 'tpa3_moments', 'tpa3_strength', 'tpa3_cross_section', 'tpa3_frequencies'}

    def __init__(self, cc):
        eom_rccsd_2pa.EOMEESinglet2PA.__init__(self, cc)
        self.tpa3_scheme = 'mixed'
        self.tpa3_moments = None
        self.tpa3_strength = None
        self.tpa3_cross_section = None
        self.tpa3_frequencies = None

    three_photon_absorption = three_photon_absorption
