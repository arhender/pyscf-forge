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

import itertools
import unittest
import numpy as np
from pyscf import gto, scf, cc, fci, ao2mo
from pyscf.cc import rccsd
from pyscf.cc import eom_rccsd_2pa, eom_rccsd_3pa


def _setup(frozen, nroots=2):
    mycc = rccsd.RCCSD(mf, frozen=frozen)
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-10
    mycc.kernel()
    mycc.solve_lambda()
    eom = eom_rccsd_3pa.EOMEESinglet3PA(mycc)
    eom.conv_tol = 1e-11
    eom.tpa_conv_tol = 1e-10
    eom.kernel(nroots=nroots)
    eom.v_left = eom.eeccsd_left_eigenvectors()
    return eom


def setUpModule():
    global mol, mf, eoms
    mol = gto.M(atom='O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    eoms = {None: _setup(None), 1: _setup(1)}


def tearDownModule():
    global mol, mf, eoms
    del mol, mf, eoms


def _random_amplitudes(eom, rng):
    return eom.vector_to_amplitudes(rng.standard_normal(eom.vector_size()))


class KnownValues(unittest.TestCase):
    def test_left_vector(self):
        # bra_ket(Dt, X) must equal left_dot for every right-type X
        rng = np.random.default_rng(3)
        for eom in eoms.values():
            mycc = eom._cc
            t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
            mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
            m1, m2 = eom.vector_to_amplitudes(eom.v_left[1])
            y1, y2 = _random_amplitudes(eom, rng)
            for l0, b1, b2 in ((1., l1, l2), (0., m1, m2), (.7, y1, y2)):
                for a in range(3):
                    dt = eom_rccsd_3pa.left_vector(mu[a], t1, t2, l0, b1, b2, mu_core[a])
                    x = (rng.standard_normal(),) + _random_amplitudes(eom, rng)
                    ref = eom_rccsd_2pa.left_dot(mu[a], t1, t2, l0, b1, b2, *x, mu_core=mu_core[a])
                    self.assertAlmostEqual(eom_rccsd_3pa.bra_ket(dt, x) / ref, 1, 11)

    def test_eta_vector(self):
        rng = np.random.default_rng(4)
        for eom in eoms.values():
            imds = eom.make_imds()
            eta = eom_rccsd_3pa.eta_vector(eom, imds)
            x1, x2 = _random_amplitudes(eom, rng)
            ref = eom_rccsd_2pa._energy_derivative(eom, imds, x1, x2)
            self.assertAlmostEqual(dot_eta(eta, x1, x2) / ref, 1, 11)

    def test_eta_vector_ccsd_class(self):
        # eris of ccsd.CCSD (the default cc.CCSD) instead of rccsd.RCCSD
        mycc = cc.CCSD(mf)
        mycc.kernel()
        eom = eom_rccsd_3pa.EOMEESinglet3PA(mycc)
        imds = eom.make_imds()
        eta = eom_rccsd_3pa.eta_vector(eom, imds)
        x1, x2 = _random_amplitudes(eom, np.random.default_rng(5))
        ref = eom_rccsd_2pa._energy_derivative(eom, imds, x1, x2)
        self.assertAlmostEqual(dot_eta(eta, x1, x2) / ref, 1, 11)

    def test_left_response(self):
        # <Y| (Hbar - E_CC - w) |X> = <Dt|X> for every right-type X, with
        # (Hbar - E_CC - w) X = (eta.X - w x0, A X - w X)
        rng = np.random.default_rng(6)
        eom = eoms[1]
        mycc = eom._cc
        imds = eom.make_imds()
        mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
        dt = eom_rccsd_3pa.left_vector(mu[2], mycc.t1, mycc.t2, 1., mycc.l1, mycc.l2, mu_core[2])
        w = .37 * eom.e[0]
        y = eom_rccsd_3pa.solve_left_response(eom, dt, w, imds, conv_tol=1e-12)
        x0 = rng.standard_normal()
        x1, x2 = _random_amplitudes(eom, rng)
        hx1, hx2 = eom.vector_to_amplitudes(eom.matvec(eom.amplitudes_to_vector(x1, x2), imds))
        hx = (eom_rccsd_2pa._energy_derivative(eom, imds, x1, x2) - w * x0, hx1 - w * x1, hx2 - w * x2)
        ref = eom_rccsd_3pa.bra_ket(dt, (x0, x1, x2))
        self.assertAlmostEqual(eom_rccsd_3pa.bra_ket(y, hx) / ref, 1, 9)

    def test_schemes_agree(self):
        # degenerate photons (the sum-over-states tests compare both schemes for
        # non-degenerate photons)
        for eom in eoms.values():
            freqs = (eom.e[1] / 3,) * 3
            a = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, scheme='mixed', conv_tol=1e-11)
            b = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, scheme='right', conv_tol=1e-11)
            scale = max(abs(a[0]).max(), abs(a[1]).max())
            self.assertGreater(scale, 1e-3)
            self.assertAlmostEqual(abs(a[0] - b[0]).max() / scale, 0, 8)
            self.assertAlmostEqual(abs(a[1] - b[1]).max() / scale, 0, 8)

    def test_degenerate_photons_symmetric(self):
        eom = eoms[None]
        m_0f, m_f0 = eom_rccsd_3pa.tpa3_moments(eom, 0, (eom.e[0] / 3,) * 3, conv_tol=1e-11)
        for perm in itertools.permutations(range(3)):
            self.assertAlmostEqual(abs(m_0f - m_0f.transpose(perm)).max(), 0, 8)
            self.assertAlmostEqual(abs(m_f0 - m_f0.transpose(perm)).max(), 0, 8)

    def test_moments_vs_sum_over_states(self):
        self._check_sum_over_states(None)

    def test_moments_vs_sum_over_states_frozen_core(self):
        self._check_sum_over_states(1)

    def _check_sum_over_states(self, frozen):
        # The resolvent expressions against the sum over all EOM states of a
        # dense Hbar, including the ground state n = 0
        eom = eoms[frozen]
        mycc = eom._cc
        f = 1
        e = eom.e[f]
        freqs = (.2 * e, .3 * e, .5 * e)
        moments = {s: eom_rccsd_3pa.tpa3_moments(eom, f, freqs, scheme=s, conv_tol=1e-11)
                   for s in ('mixed', 'right')}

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
        zero = (np.zeros_like(t1), np.zeros_like(t2))
        lefts = [(1., l1, l2)] + [(0.,) + amps(v) for v in lvecs]
        rights = [(1.,) + zero] + [(eom_rccsd_2pa.r0_of(eom, imds, *amps(v), ev),) + amps(v)
                                   for ev, v in zip(w, rvecs.T)]
        rf = amps(eom.v[f])
        right_f = (eom_rccsd_2pa.r0_of(eom, imds, *rf, e),) + rf
        left_f = (0.,) + amps(eom.v_left[f])
        omega = np.hstack([0., w])

        def mubar(a, ket):
            return eom_rccsd_2pa.right_vector(mu[a], t1, t2, ket[1], ket[2], ket[0], mu_core[a])

        # P[a][m, n] = <L_m| mubar^a |R_n>
        kets = [[mubar(a, r) for r in rights] for a in range(3)]
        P = np.array([[[eom_rccsd_3pa.bra_ket(lv, k) for k in kets[a]] for lv in lefts]
                      for a in range(3)])
        row_f = np.array([[eom_rccsd_3pa.bra_ket(left_f, k) for k in kets[a]] for a in range(3)])
        col_f = np.array([[eom_rccsd_3pa.bra_ket(lv, mubar(a, right_f)) for lv in lefts]
                          for a in range(3)])
        m_f0 = np.zeros((3, 3, 3))
        m_0f = np.zeros((3, 3, 3))
        for idx in itertools.product(range(3), repeat=3):
            for p1, p2, p3 in itertools.permutations(range(3)):
                i1, i2, i3 = idx[p1], idx[p2], idx[p3]
                d1 = 1 / (omega - freqs[p1])
                d2 = 1 / (omega - freqs[p1] - freqs[p2])
                m_f0[idx] += row_f[i3].dot(d2 * P[i2].dot(d1 * P[i1][:, 0]))
                m_0f[idx] += (P[i1][0] * d1).dot(P[i2].dot(d2 * col_f[i3]))
        scale = max(abs(m_0f).max(), abs(m_f0).max())
        for s, (a, b) in moments.items():
            self.assertAlmostEqual(abs(a - m_0f).max() / scale, 0, 7)
            self.assertAlmostEqual(abs(b - m_f0).max() / scale, 0, 7)

    def test_origin_invariance(self):
        # Shifting the dipole origin adds a constant to mubar. The complete
        # resolvent cancels it, provided the ground-state (x0) components are kept.
        for (frozen, eom), s in zip(eoms.items(), ('right', 'mixed')):
            mycc = eom._cc
            mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
            ncore = np.count_nonzero(~mycc.get_frozen_mask() & (mycc.mo_occ > 0))
            shift = np.array([.3, -.2, .5])
            mu1 = mu - shift[:, None, None] * np.eye(mu.shape[1])
            mu_core1 = mu_core - 2 * ncore * shift
            e = eom.e[1]
            freqs = (.25 * e, .35 * e, .4 * e)
            ref = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, scheme=s, conv_tol=1e-11)
            new = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, mu=mu1, mu_core=mu_core1, scheme=s,
                                             conv_tol=1e-11)
            scale = abs(ref[1]).max()
            self.assertAlmostEqual(abs(new[0] - ref[0]).max() / scale, 0, 7)
            self.assertAlmostEqual(abs(new[1] - ref[1]).max() / scale, 0, 7)

    def test_heh_vs_fci(self):
        # EOM-CCSD is exact for two electrons; compare with an FCI sum over states
        mol = gto.M(atom='He 0 0 0; H 0 0 1.46', charge=1, basis='6-31g**', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mycc = cc.CCSD(mf)
        mycc.conv_tol = 1e-12
        mycc.conv_tol_normt = 1e-10
        mycc.kernel()
        mycc.solve_lambda()
        eom = eom_rccsd_3pa.EOMEESinglet3PA(mycc)
        eom.conv_tol = 1e-11
        eom.tpa_conv_tol = 1e-10
        eom.kernel(nroots=2)
        exci, m_0f, m_f0, delta, _ = eom.three_photon_absorption()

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
        # dip[x, i, j] = <i|mu^x|j>
        dip = np.array([[np.einsum('xpq,qp->x', mu, fci.direct_spin1.trans_rdm1(ci, cj, norb, (1, 1)))
                         for cj in c] for ci in c]).transpose(2, 0, 1)
        for k in range(2):
            f = np.argmin(abs(e - exci[k]))
            self.assertAlmostEqual(e[f], exci[k], 8)
            w = exci[k] / 3
            d1 = 1 / (e - w)
            d2 = 1 / (e - 2 * w)
            m = np.einsum('cn,n,bnm,m,am->abc', dip[:, f], d2, dip, d1, dip[:, :, 0])
            m = sum(m.transpose(p) for p in itertools.permutations(range(3)))
            s = np.einsum('abc,def->abcdef', m_0f[k], m_f0[k])
            s_ref = np.einsum('abc,def->abcdef', m, m)
            self.assertAlmostEqual(abs(s - s_ref).max() / abs(s_ref).max(), 0, 6)
            self.assertAlmostEqual(delta['linear'][k] / eom_rccsd_3pa.tpa3_strength(m, m), 1, 6)

    def test_degenerate_states(self):
        # The strength tensor summed over the components of a degenerate state must
        # rotate with the molecule as a rank-6 tensor (see the 2PA test)
        def summed_tensors(axis):
            mol = gto.M(atom=[('N', -.55 * axis), ('N', .55 * axis)], basis='sto-3g', verbose=0)
            mycc = rccsd.RCCSD(scf.RHF(mol).run(conv_tol=1e-12))
            mycc.conv_tol = 1e-11
            mycc.conv_tol_normt = 1e-9
            mycc.kernel()
            eom = eom_rccsd_3pa.EOMEESinglet3PA(mycc)
            eom.conv_tol = 1e-10
            eom.kernel(nroots=6)
            exci, m_0f, m_f0 = eom.three_photon_absorption()[:3]
            groups = np.split(np.arange(exci.size), np.where(np.diff(exci) > 1e-5)[0] + 1)[:-1]
            return ([len(g) for g in groups],
                    [np.einsum('fabc,fdeg->abcdeg', m_0f[g], m_f0[g]) for g in groups])

        n = np.array([1., 2., 2.]) / 3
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
            for k in range(6):
                a = np.tensordot(rot, a, axes=([1], [k]))
                a = np.moveaxis(a, 0, k)
            self.assertAlmostEqual(abs(a - b).max() / scale, 0, 6)

    def test_frequency_arguments(self):
        eom = eom_rccsd_3pa.EOMEESinglet3PA(eoms[None]._cc)
        eom.e, eom.v, eom.v_left = eoms[None].e, eoms[None].v, eoms[None].v_left
        eom.tpa_conv_tol = 1e-10
        e = np.atleast_1d(eom.e)
        w = .2 * e[0]

        # the default is degenerate photons, the same as (None, None, None)
        _, m_0f, m_f0, delta, sigma = eom.three_photon_absorption(states=[0])
        self.assertAlmostEqual(abs(eom.tpa3_frequencies - e[0] / 3).max(), 0, 12)
        ref = eom.three_photon_absorption(states=[0], frequencies=(None, None, None))
        self.assertAlmostEqual(abs(ref[1] - m_0f).max(), 0, 7)
        self.assertAlmostEqual(abs(ref[2] - m_f0).max(), 0, 7)
        # w^3 = w_a w_b w_c in the cross section
        ref = eom_rccsd_3pa.cross_section_3pa(delta['linear'], (e[0] / 3)**3)
        self.assertAlmostEqual(sigma['linear'][0] / ref[0], 1, 12)

        # one photon fixed; the other two share the rest
        _, m_0f, m_f0 = eom.three_photon_absorption(states=[0], frequencies=(w, None, None))[:3]
        rest = (e[0] - w) / 2
        self.assertAlmostEqual(abs(eom.tpa3_frequencies - [[w, rest, rest]]).max(), 0, 12)
        ref = eom_rccsd_3pa.tpa3_moments(eom, 0, (w, rest, rest), conv_tol=1e-10)
        self.assertAlmostEqual(abs(ref[0] - m_0f[0]).max(), 0, 7)
        self.assertAlmostEqual(abs(ref[1] - m_f0[0]).max(), 0, 7)
        # permuting the photons permutes the tensor indices
        swapped = eom.three_photon_absorption(states=[0], frequencies=(None, w, None))[:3]
        self.assertAlmostEqual(abs(swapped[1][0] - m_0f[0].transpose(1, 0, 2)).max(), 0, 7)
        self.assertAlmostEqual(abs(swapped[2][0] - m_f0[0].transpose(1, 0, 2)).max(), 0, 7)

        # one triple per state
        eom.three_photon_absorption(states=[0, 1], frequencies=[(w, None, None), None])
        self.assertAlmostEqual(abs(eom.tpa3_frequencies - [[w, rest, rest], [e[1] / 3] * 3]).max(), 0, 12)

        with self.assertRaises(ValueError):
            eom.three_photon_absorption(states=[0], frequencies=(w, w, w))
        with self.assertRaises(ValueError):
            eom.three_photon_absorption(states=[0, 1], frequencies=[(w, None, None)] * 3)
        with self.assertRaises(ValueError):
            eom_rccsd_3pa.tpa3_moments(eom, 0, (w, w, e[0] - 2 * w), scheme='left')

    def test_strength(self):
        # <cos^6> = 1/7 for a tensor with only T_zzz
        t = np.zeros((3, 3, 3))
        t[2, 2, 2] = 1
        self.assertAlmostEqual(eom_rccsd_3pa.tpa3_strength(t, t), 1 / 7., 14)
        # the six T_xyz entries: 36 <x^2 y^2 z^2> = 36/105
        t = np.zeros((3, 3, 3))
        for p in itertools.permutations(range(3)):
            t[p] = 1
        self.assertAlmostEqual(eom_rccsd_3pa.tpa3_strength(t, t), 12 / 35., 14)
        # Two different non-symmetric tensors: e.T.e e only sees the symmetrized
        # tensors, for which the average is (3 F + 2 G) / 35
        rng = np.random.default_rng(7)
        a, b = rng.standard_normal((2, 3, 3, 3))
        sa, sb = (sum(t.transpose(p) for p in itertools.permutations(range(3))) / 6 for t in (a, b))
        ref = (3 * np.einsum('iij->j', sa).dot(np.einsum('kkj->j', sb))
               + 2 * np.einsum('ijk,ijk', sa, sb)) / 35
        self.assertAlmostEqual(eom_rccsd_3pa.tpa3_strength(a, b) / ref, 1, 12)


def dot_eta(eta, x1, x2):
    return eom_rccsd_2pa.dot(eta[0], eta[1], x1, x2)


if __name__ == '__main__':
    print('Full Tests for EOM-EE-CCSD three-photon absorption')
    unittest.main()
