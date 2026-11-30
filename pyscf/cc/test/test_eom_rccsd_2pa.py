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

import unittest
import numpy as np
from pyscf import gto, scf, cc, fci, ao2mo
from pyscf.data import nist
from pyscf.cc import rccsd, eom_rccsd
from pyscf.cc import eom_rccsd_2pa


def _setup(frozen):
    mycc = rccsd.RCCSD(mf, frozen=frozen)
    mycc.conv_tol = 1e-10
    mycc.conv_tol_normt = 1e-8
    mycc.kernel()
    mycc.solve_lambda()
    eom = eom_rccsd.EOMEESinglet(mycc)
    eom.conv_tol = 1e-10
    eom.kernel(nroots=3)
    eom.v_left = eom.eeccsd_left_eigenvectors()
    return eom


def setUpModule():
    global mol, mf, eoms
    mol = gto.M(atom='O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    eoms = {None: _setup(None), 1: _setup(1)}


def tearDownModule():
    global mol, mf, eoms
    del mol, mf, eoms


def _amplitudes(eom):
    rs = [eom.vector_to_amplitudes(v) for v in eom.v]
    ls = [eom.vector_to_amplitudes(v) for v in eom.v_left]
    return rs, ls


class KnownValues(unittest.TestCase):
    def test_xi_vs_ccsd_residual(self):
        # xi(T) is the CCSD residual of the Hamiltonian H = mu (no ERIs)
        mycc = eoms[None]._cc
        t1, t2 = mycc.t1, mycc.t2
        nocc = t1.shape[0]
        mu = eom_rccsd_2pa.dipole_integrals(eoms[None])[0]
        eris = mycc.ao2mo()
        for key in ('oooo', 'ovoo', 'oovv', 'ovvo', 'ovov', 'ovvv', 'vvvv'):
            setattr(eris, key, np.zeros_like(np.asarray(getattr(eris, key))))
        eia = eris.mo_energy[:nocc, None] - eris.mo_energy[None, nocc:]
        eijab = eia[:, None, :, None] + eia[None, :, None, :]
        for x in range(3):
            eris.fock = mu[x]
            t1new, t2new = rccsd.update_amps(mycc, t1, t2, eris)
            _, xi1, xi2 = eom_rccsd_2pa.xi(mu[x], t1, t2)
            self.assertAlmostEqual(abs((t1new - t1) * eia - xi1).max(), 0, 12)
            self.assertAlmostEqual(abs((t2new - t2) * eijab - xi2).max(), 0, 12)

    def test_matvec_is_residual_jacobian(self):
        # The right vectors are built as derivatives of the CCSD residual. They
        # are only valid right-hand sides for matvec if matvec is the Jacobian of
        # that residual in the same representation.
        eom = eoms[None]
        mycc = eom._cc
        t1, t2 = mycc.t1, mycc.t2
        nocc = t1.shape[0]
        eris = mycc.ao2mo()
        eia = eris.mo_energy[:nocc, None] - eris.mo_energy[None, nocc:]
        eijab = eia[:, None, :, None] + eia[None, :, None, :]

        def residual(t1, t2):
            t1new, t2new = rccsd.update_amps(mycc, t1, t2, eris)
            return eom.amplitudes_to_vector((t1new - t1) * eia, (t2new - t2) * eijab)

        r1, r2 = eom.vector_to_amplitudes(eom.v[0])
        h = 1e-4
        ref = (residual(t1 + h*r1, t2 + h*r2) - residual(t1 - h*r1, t2 - h*r2)) / (2*h)
        self.assertAlmostEqual(abs(eom.matvec(eom.v[0]) - ref).max(), 0, 8)

    def test_transition_dipoles(self):
        for frozen, eom in eoms.items():
            mycc = eom._cc
            t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
            mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
            dip_0n, dip_n0 = eom.transition_dipole()
            rs, ls = _amplitudes(eom)
            for n, ((r1, r2), (m1, m2)) in enumerate(zip(rs, ls)):
                r0 = -eom_rccsd_2pa.dot(l1, l2, r1, r2)
                for x in range(3):
                    _, xi1, xi2 = eom_rccsd_2pa.right_vector(mu[x], t1, t2, mu_core=mu_core[x])
                    self.assertAlmostEqual(eom_rccsd_2pa.dot(m1, m2, xi1, xi2), dip_n0[n, x], 10)
                    val = eom_rccsd_2pa.left_dot(mu[x], t1, t2, 1., l1, l2, r0, r1, r2, mu_core[x])
                    self.assertAlmostEqual(val, dip_0n[n, x], 10)

    def test_excited_state_moments(self):
        # <0|L_n mubar R_m|0> as L_n . D[R_m] and as the left contraction of L_n
        # with R_m must agree. This checks the excited-state right vectors D[R].
        eom = eoms[1]
        mycc = eom._cc
        t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
        mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
        rs, ls = _amplitudes(eom)
        for m1, m2 in ls:
            for r1, r2 in rs:
                r0 = -eom_rccsd_2pa.dot(l1, l2, r1, r2)
                for x in range(3):
                    _, d1, d2 = eom_rccsd_2pa.right_vector(mu[x], t1, t2, r1, r2, r0, mu_core[x])
                    ref = eom_rccsd_2pa.left_dot(mu[x], t1, t2, 0., m1, m2, r0, r1, r2, mu_core[x])
                    self.assertAlmostEqual(eom_rccsd_2pa.dot(m1, m2, d1, d2), ref, 12)

    def test_moments_vs_sum_over_states(self):
        self._check_sum_over_states(None)

    def test_moments_vs_sum_over_states_frozen_core(self):
        self._check_sum_over_states(1)

    def _check_sum_over_states(self, frozen):
        # Eqs. 39 and 44 against Eqs. 28-29 summed over all EOM states of a dense
        # Hbar, including the ground state n = 0
        mol = gto.M(atom='O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5', basis='sto-3g', verbose=0)
        mycc = rccsd.RCCSD(scf.RHF(mol).run(conv_tol=1e-12), frozen=frozen)
        mycc.conv_tol = 1e-12
        mycc.conv_tol_normt = 1e-10
        mycc.kernel()
        mycc.solve_lambda()
        eom = eom_rccsd_2pa.EOMEESinglet2PA(mycc)
        eom.conv_tol = 1e-11
        eom.kernel(nroots=2)
        eom.v_left = eom.eeccsd_left_eigenvectors()
        f = 1
        freqs = (.3 * eom.e[f], .7 * eom.e[f])
        m_0f, m_f0 = eom_rccsd_2pa.tpa_moments(eom, f, freqs, conv_tol=1e-10)

        t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
        imds = eom.make_imds()
        mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
        size = eom.vector_size()
        unit = np.eye(size)
        amps = eom.vector_to_amplitudes
        hbar = np.array([eom.matvec(v, imds) for v in unit]).T
        metric = np.array([[eom_rccsd_2pa.dot(*amps(a), *amps(b)) for b in unit] for a in unit])
        w, rvecs = np.linalg.eig(hbar)
        w, rvecs = w.real, rvecs.real
        lvecs = np.linalg.solve(metric, np.linalg.inv(rvecs).T).T
        # left and right states (l0, L) and (r0, R), the ground state first
        zero = (np.zeros_like(t1), np.zeros_like(t2))
        lefts = [(1., (l1, l2))] + [(0., amps(v)) for v in lvecs]
        rights = [(1., zero)] + [(eom_rccsd_2pa.r0_of(eom, imds, *amps(v), e), amps(v))
                                 for e, v in zip(w, rvecs.T)]
        rf = amps(eom.v[f])
        right_f = (eom_rccsd_2pa.r0_of(eom, imds, *rf, eom.e[f]), rf)
        left_f = (0., amps(eom.v_left[f]))
        omega = np.hstack([0., w])

        def moment(a, left, right):
            return eom_rccsd_2pa.left_dot(mu[a], t1, t2, left[0], *left[1], right[0], *right[1],
                                          mu_core=mu_core[a])

        def moments(a, left=None, right=None):
            if left is None:
                return np.array([moment(a, lv, right) for lv in lefts])
            return np.array([moment(a, left, rv) for rv in rights])

        wa, wb = freqs
        for a in range(3):
            for b in range(3):
                ref = -(np.sum(moments(a, left=lefts[0]) * moments(b, right=right_f) / (omega - wa))
                        + np.sum(moments(b, left=lefts[0]) * moments(a, right=right_f) / (omega - wb)))
                self.assertAlmostEqual(m_0f[a, b], ref, 8)
                ref = -(np.sum(moments(b, left=left_f) * moments(a, right=rights[0]) / (omega - wa))
                        + np.sum(moments(a, left=left_f) * moments(b, right=rights[0]) / (omega - wb)))
                self.assertAlmostEqual(m_f0[a, b], ref, 8)

    def test_heh_vs_fci(self):
        # EOM-CCSD is exact for two electrons; compare with an FCI sum over states.
        # This test uses the default cc.CCSD class (ccsd.CCSD), the others RCCSD.
        mol = gto.M(atom='He 0 0 0; H 0 0 1.46', charge=1, basis='6-31g**', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mycc = cc.CCSD(mf)
        mycc.conv_tol = 1e-12
        mycc.conv_tol_normt = 1e-10
        mycc.kernel()
        eom = eom_rccsd_2pa.EOMEESinglet2PA(mycc)
        eom.conv_tol = 1e-11
        eom.tpa_conv_tol = 1e-10
        eom.kernel(nroots=2)
        exci, m_0f, m_f0, delta, _ = eom.two_photon_absorption()

        mu = eom_rccsd_2pa.dipole_integrals(eom)[0]
        mo = mf.mo_coeff
        norb = mo.shape[1]
        h2 = fci.direct_spin1.absorb_h1e(mo.T.dot(mf.get_hcore()).dot(mo), ao2mo.full(mol, mo),
                                         norb, (1, 1), .5)
        ham = np.array([fci.direct_spin1.contract_2e(h2, v, norb, (1, 1)).ravel()
                        for v in np.eye(norb**2)])
        e, c = np.linalg.eigh(ham)
        c = c.T.reshape(-1, norb, norb)
        singlet = abs(c - c.transpose(0, 2, 1)).max(axis=(1, 2)) < 1e-8
        e = e[singlet] - e[singlet][0]
        c = c[singlet]
        dip = np.array([[np.einsum('xpq,qp->x', mu, fci.direct_spin1.trans_rdm1(ci, cj, norb, (1, 1)))
                         for cj in c] for ci in c])
        for k in range(2):
            f = np.argmin(abs(e - exci[k]))
            self.assertAlmostEqual(e[f], exci[k], 8)
            m = -np.einsum('nb,na,n->ab', dip[f], dip[:, 0], 1 / (e - exci[k] / 2))
            m = m + m.T
            self.assertAlmostEqual(abs(np.einsum('ab,cd->abcd', m_0f[k], m_f0[k])
                                       - np.einsum('ab,cd->abcd', m, m)).max(), 0, 6)
            for p in eom_rccsd_2pa.POLARIZATIONS:
                self.assertAlmostEqual(delta[p][k] / eom_rccsd_2pa.tpa_strength(m, m, p), 1, 6)

    def test_degenerate_states(self):
        # The components of a degenerate state come out of the left and right
        # solvers in arbitrary bases. The transition tensor summed over the
        # components, S_abcd = sum_f M^{0<-f}_ab M^{f<-0}_cd, is independent of
        # that basis only if L and R are biorthonormal within the degenerate
        # space. It must then rotate with the molecule as a rank-4 tensor.
        def summed_tensors(axis):
            mol = gto.M(atom=[('N', -.55 * axis), ('N', .55 * axis)], basis='sto-3g', verbose=0)
            mycc = rccsd.RCCSD(scf.RHF(mol).run(conv_tol=1e-12))
            mycc.conv_tol = 1e-11
            mycc.conv_tol_normt = 1e-9
            mycc.kernel()
            eom = eom_rccsd_2pa.EOMEESinglet2PA(mycc)
            eom.conv_tol = 1e-10
            eom.kernel(nroots=6)
            exci, m_0f, m_f0 = eom.two_photon_absorption()[:3]
            # group the roots into degenerate sets, dropping the last set, which
            # nroots may cut off
            groups = np.split(np.arange(exci.size), np.where(np.diff(exci) > 1e-5)[0] + 1)[:-1]
            return ([len(g) for g in groups],
                    [np.einsum('fab,fcd->abcd', m_0f[g], m_f0[g]) for g in groups])

        n = np.array([1., 2., 2.]) / 3
        # rotation taking z to n
        v = np.cross([0, 0, 1], n)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + vx + vx.dot(vx) / (1 + n[2])
        n1, s1 = summed_tensors(np.array([0., 0., 1.]))
        n2, s2 = summed_tensors(n)
        self.assertIn(2, n1)
        self.assertEqual(n1, n2)
        scale = max(abs(s).max() for s in s1)
        self.assertGreater(scale, 1e-2)
        for a, b in zip(s1, s2):
            a = np.einsum('pa,qb,rc,sd,abcd->pqrs', rot, rot, rot, rot, a)
            self.assertAlmostEqual(abs(a - b).max() / scale, 0, 6)

    def test_frequency_arguments(self):
        eom = eom_rccsd_2pa.EOMEESinglet2PA(eoms[None]._cc)
        eom.e, eom.v, eom.v_left = eoms[None].e, eoms[None].v, eoms[None].v_left
        eom.tpa_conv_tol = 1e-10
        e = np.atleast_1d(eom.e)
        w = .4 * e[0]

        # the default is degenerate photons, the same as (None, None)
        _, m_0f, m_f0, delta, sigma = eom.two_photon_absorption(states=[0])
        self.assertAlmostEqual(abs(eom.tpa_frequencies - e[0] / 2).max(), 0, 12)
        ref = eom.two_photon_absorption(states=[0], frequencies=(None, None))
        self.assertAlmostEqual(abs(ref[1] - m_0f).max(), 0, 7)
        self.assertAlmostEqual(abs(ref[2] - m_f0).max(), 0, 7)

        # one photon fixed, the other from the resonance condition
        _, m_0f, m_f0, delta, sigma = eom.two_photon_absorption(states=[0], frequencies=(w, None))
        self.assertAlmostEqual(abs(eom.tpa_frequencies - [[w, e[0] - w]]).max(), 0, 12)
        ref = eom_rccsd_2pa.tpa_moments(eom, 0, (w, e[0] - w), conv_tol=1e-10)
        self.assertAlmostEqual(abs(ref[0] - m_0f[0]).max(), 0, 7)
        self.assertAlmostEqual(abs(ref[1] - m_f0[0]).max(), 0, 7)
        # Eq. 32 with w^2 = w_a w_b for non-degenerate photons
        ref = eom_rccsd_2pa.cross_section_gm(delta['linear'], np.sqrt(w * (e[0] - w)))
        self.assertAlmostEqual(sigma['linear'][0] / ref[0], 1, 12)
        # swapping the photons transposes the moments
        swapped = eom.two_photon_absorption(states=[0], frequencies=(None, w))
        self.assertAlmostEqual(abs(swapped[1][0] - m_0f[0].T).max(), 0, 7)
        self.assertAlmostEqual(abs(swapped[2][0] - m_f0[0].T).max(), 0, 7)

        # one pair per state
        eom.two_photon_absorption(states=[0, 1], frequencies=[(w, None), (None, None)])
        self.assertAlmostEqual(abs(eom.tpa_frequencies - [[w, e[0] - w], [e[1] / 2] * 2]).max(), 0, 12)

        with self.assertRaises(ValueError):
            eom.two_photon_absorption(states=[0], frequencies=(w, w))
        with self.assertRaises(ValueError):
            eom.two_photon_absorption(states=[0, 1], frequencies=[(w, None)] * 3)

    def test_water_aug_cc_pvtz_slow(self):
        # Nanda & Krylov 2015, supplementary Table S3 (EOM-CCSD, all electrons,
        # degenerate photons). Q-Chem used loose thresholds there (response
        # equations 1e-6, EOM 1e-5), so agreement is to about 0.3%.
        mol = gto.M(atom='O 0 0 0.117219; H -0.759060 0 -0.468877; H 0.759060 0 -0.468877',
                    basis='aug-cc-pvtz', verbose=0)
        mycc = cc.CCSD(scf.RHF(mol).run(conv_tol=1e-10))
        mycc.conv_tol = 1e-9
        mycc.conv_tol_normt = 1e-7
        mycc.kernel()
        eom = eom_rccsd_2pa.EOMEESinglet2PA(mycc)
        eom.conv_tol = 1e-8
        eom.kernel(nroots=5)
        # 1B1, 1A2, 1A1, 2B1, 2A1: (excitation energy in eV, delta in a.u.)
        ref = [(7.608, 4.826), (9.368, 45.349), (9.948, 9.192), (10.815, 38.564), (11.366, 281.453)]
        exci, _, _, delta, _ = eom.two_photon_absorption()
        for k, (eex, d) in enumerate(ref):
            self.assertAlmostEqual(exci[k] * nist.HARTREE2EV, eex, 2)
            self.assertAlmostEqual(delta['linear'][k] / d, 1, 2)

    def test_strength_and_units(self):
        # A scalar transition tensor cannot be excited by perpendicular or by
        # same-sense circularly polarized photons
        m = np.eye(3)
        self.assertAlmostEqual(eom_rccsd_2pa.tpa_strength(m, m, 'perpendicular'), 0, 14)
        self.assertAlmostEqual(eom_rccsd_2pa.tpa_strength(m, m, 'circular'), 0, 14)
        self.assertAlmostEqual(eom_rccsd_2pa.tpa_strength(m, m, 'linear'), 1, 14)
        # GFP chromophore, Nanda & Krylov 2015 Table II and text: 977.762 a.u. at
        # 3.9667 eV is 5.64 GM
        sigma = eom_rccsd_2pa.cross_section_gm(977.762, 3.9667 / 2 / nist.HARTREE2EV)
        self.assertAlmostEqual(sigma, 5.64, 2)

    def test_reference_values(self):
        # Nanda & Krylov 2015, supplementary Tables S1 and S2 (STO-3G, Q-Chem).
        # The individual moments depend on the normalization of R and L; only
        # the products M^{0<-f}_ab M^{f<-0}_cd are compared.
        def run(atom, charge, nroots):
            mol = gto.M(atom=atom, charge=charge, basis='sto-3g', verbose=0)
            mycc = rccsd.RCCSD(scf.RHF(mol).run(conv_tol=1e-12))
            mycc.conv_tol = 1e-12
            mycc.conv_tol_normt = 1e-10
            mycc.kernel()
            eom = eom_rccsd_2pa.EOMEESinglet2PA(mycc)
            eom.conv_tol = 1e-11
            eom.tpa_conv_tol = 1e-10
            eom.kernel(nroots=nroots)
            return eom

        # HeH+, S_zzzz of the 1A1 (23.156 eV) and 2A1 (59.331 eV) states
        eom = run('He 0 0 0; H 0 0 0.913943', 1, 2)
        exci, m_0f, m_f0 = eom.two_photon_absorption()[:3]
        self.assertAlmostEqual(exci[0] * nist.HARTREE2EV, 23.156, 3)
        self.assertAlmostEqual(exci[1] * nist.HARTREE2EV, 59.331, 3)
        self.assertAlmostEqual(m_0f[0, 2, 2] * m_f0[0, 2, 2], 17.452608, 5)
        self.assertAlmostEqual(m_0f[1, 2, 2] * m_f0[1, 2, 2], 9.927549, 5)

        # H2O, diagonal moments (M^{f<-0}_aa, M^{0<-f}_aa) of the 1A1 and 2A1 states
        eom = run('''O  0.0000000000 0. 0.1365337118
                     H -0.7688324634 0. -0.5461348470
                     H  0.7688324634 0. -0.5461348470''', 0, 6)
        ref = {2: (15.512, [[1.609281, 1.365591], [-0.363827, -0.358277], [2.390581, 2.319297]]),
               5: (25.472, [[2.212983, 1.529611], [0.491800, 0.478430], [1.635146, 1.769146]])}
        exci, m_0f, m_f0 = eom.two_photon_absorption(states=list(ref))[:3]
        for k, (eex, moments) in enumerate(ref.values()):
            self.assertAlmostEqual(exci[k] * nist.HARTREE2EV, eex, 3)
            moments = np.array(moments)
            s_ref = np.einsum('a,b->ab', moments[:, 1], moments[:, 0])
            s = np.einsum('a,b->ab', m_0f[k].diagonal(), m_f0[k].diagonal())
            self.assertAlmostEqual(abs(s / s_ref - 1).max(), 0, 4)


if __name__ == '__main__':
    print('Full Tests for EOM-EE-CCSD two-photon absorption')
    unittest.main()
