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
Two- and three-photon absorption with density-fitted CCSD (pyscf.cc.dfccsd.RCCSD).
The internal checks of test_eom_rccsd_2pa and test_eom_rccsd_3pa are repeated
with the density-fitted matrix-vector products, the HeH+ check against FCI uses
the same density-fitted Hamiltonian, and the results are compared with
conventional CCSD.
'''

import itertools
import unittest
import numpy as np
from pyscf import gto, scf, cc, fci, ao2mo
from pyscf.cc import rccsd, dfccsd, eom_rccsd
from pyscf.cc import eom_rccsd_2pa, eom_rccsd_3pa


def _setup(mf, frozen=None, nroots=2):
    mycc = cc.CCSD(mf, frozen=frozen)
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
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
    eoms = {None: _setup(mf), 1: _setup(mf, 1)}


def tearDownModule():
    global mol, mf, eoms
    del mol, mf, eoms


def _random_amplitudes(eom, rng):
    return eom.vector_to_amplitudes(rng.standard_normal(eom.vector_size()))


class KnownValues(unittest.TestCase):
    def test_df_integrals(self):
        # The other tests run with the fitted vvvv stored (cache_df_vvvv, the default);
        # test_cached_vvvv compares that with the density-fitted contraction
        for eom in eoms.values():
            self.assertIsInstance(eom._cc, dfccsd.RCCSD)
            eris = eom.make_imds().eris
            self.assertIsInstance(eris, eom_rccsd_2pa._DFERIsWithVVVV)
            vvL = np.asarray(eris.vvL)
            self.assertAlmostEqual(abs(eris.vvvv - vvL.dot(vvL.T)).max(), 0, 12)

    def test_cached_vvvv(self):
        # matvec, l_matvec and the diagonal with and without the stored vvvv
        rng = np.random.default_rng(8)
        for eom in eoms.values():
            imds = eom.make_imds()
            eom.cache_df_vvvv = False
            try:
                ref = eom.make_imds()
            finally:
                eom.cache_df_vvvv = True
            self.assertIsNone(ref.eris.vvvv)
            self.assertIsNotNone(imds.eris.vvvv)
            x = rng.standard_normal(eom.vector_size())
            hx = eom.matvec(x, imds)
            self.assertAlmostEqual(abs(hx - eom.matvec(x, ref)).max() / abs(hx).max(), 0, 12)
            hx = eom.l_matvec(x, imds)
            self.assertAlmostEqual(abs(hx - eom.l_matvec(x, ref)).max() / abs(hx).max(), 0, 12)
            self.assertAlmostEqual(abs(eom.get_diag(imds) - eom.get_diag(ref)).max(), 0, 12)

        # the cache is skipped when it does not fit, and the input is not modified
        eris = eom._cc.ao2mo()
        self.assertIs(eom_rccsd_2pa.cache_df_vvvv(eom._cc, eris, max_memory=0), eris)
        cached = eom_rccsd_2pa.cache_df_vvvv(eom._cc, eris)
        self.assertIsNotNone(cached.vvvv)
        self.assertIsNone(eris.vvvv)

    def test_diag(self):
        # Without the stored vvvv, get_diag adds the (aa|bb) term that eeccsd_diag
        # omits for DF integrals; the result must equal eeccsd_diag with the fitted
        # vvvv stored in full
        for eom in eoms.values():
            imds = eom_rccsd.EOMEESinglet.make_imds(eom)
            self.assertIsNone(imds.eris.vvvv)
            diag = eom.get_diag(imds)
            vvL = np.asarray(imds.eris.vvL)
            imds.eris.vvvv = ao2mo.restore(1, vvL.dot(vvL.T), imds.t1.shape[1])
            ref = eom_rccsd.eeccsd_diag(eom, imds)[0]
            self.assertAlmostEqual(abs(diag - ref).max(), 0, 12)

    def test_eta_vector(self):
        rng = np.random.default_rng(4)
        for eom in eoms.values():
            imds = eom.make_imds()
            eta = eom_rccsd_3pa.eta_vector(eom, imds)
            x1, x2 = _random_amplitudes(eom, rng)
            ref = eom_rccsd_2pa._energy_derivative(eom, imds, x1, x2)
            self.assertAlmostEqual(eom_rccsd_2pa.dot(eta[0], eta[1], x1, x2) / ref, 1, 11)

    def test_schemes_agree(self):
        for eom in eoms.values():
            freqs = (eom.e[1] / 3,) * 3
            a = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, scheme='mixed', conv_tol=1e-11)
            b = eom_rccsd_3pa.tpa3_moments(eom, 1, freqs, scheme='right', conv_tol=1e-11)
            scale = max(abs(a[0]).max(), abs(a[1]).max())
            self.assertGreater(scale, 1e-3)
            self.assertAlmostEqual(abs(a[0] - b[0]).max() / scale, 0, 8)
            self.assertAlmostEqual(abs(a[1] - b[1]).max() / scale, 0, 8)

    def test_moments_vs_sum_over_states(self):
        self._check_sum_over_states(None)

    def test_moments_vs_sum_over_states_frozen_core(self):
        self._check_sum_over_states(1)

    def _check_sum_over_states(self, frozen):
        # 2PA and 3PA resolvent expressions against the sum over all EOM states
        # of the dense density-fitted Hbar, including the ground state n = 0
        eom = eoms[frozen]
        mycc = eom._cc
        f = 1
        e = eom.e[f]
        t1, t2, l1, l2 = mycc.t1, mycc.t2, mycc.l1, mycc.l2
        imds = eom.make_imds()
        mu, mu_core = eom_rccsd_2pa.dipole_integrals(eom)
        unit = np.eye(eom.vector_size())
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

        # 2PA, Eqs. 28-29 of Nanda and Krylov
        wa, wb = freqs = (.3 * e, .7 * e)
        m_0f, m_f0 = eom_rccsd_2pa.tpa_moments(eom, f, freqs, conv_tol=1e-10)
        ref_0f = -(np.einsum('an,bn,n->ab', P[:, 0], col_f, 1 / (omega - wa))
                   + np.einsum('bn,an,n->ab', P[:, 0], col_f, 1 / (omega - wb)))
        ref_f0 = -(np.einsum('bn,an,n->ab', row_f, P[:, :, 0], 1 / (omega - wa))
                   + np.einsum('an,bn,n->ab', row_f, P[:, :, 0], 1 / (omega - wb)))
        scale = max(abs(ref_0f).max(), abs(ref_f0).max())
        self.assertAlmostEqual(abs(m_0f - ref_0f).max() / scale, 0, 8)
        self.assertAlmostEqual(abs(m_f0 - ref_f0).max() / scale, 0, 8)

        # 3PA, both schemes
        freqs = (.2 * e, .3 * e, .5 * e)
        ref_f0 = np.zeros((3, 3, 3))
        ref_0f = np.zeros((3, 3, 3))
        for idx in itertools.product(range(3), repeat=3):
            for p1, p2, p3 in itertools.permutations(range(3)):
                i1, i2, i3 = idx[p1], idx[p2], idx[p3]
                d1 = 1 / (omega - freqs[p1])
                d2 = 1 / (omega - freqs[p1] - freqs[p2])
                ref_f0[idx] += row_f[i3].dot(d2 * P[i2].dot(d1 * P[i1][:, 0]))
                ref_0f[idx] += (P[i1][0] * d1).dot(P[i2].dot(d2 * col_f[i3]))
        scale = max(abs(ref_0f).max(), abs(ref_f0).max())
        for s in ('mixed', 'right'):
            m_0f, m_f0 = eom_rccsd_3pa.tpa3_moments(eom, f, freqs, scheme=s, conv_tol=1e-11)
            self.assertAlmostEqual(abs(m_0f - ref_0f).max() / scale, 0, 7)
            self.assertAlmostEqual(abs(m_f0 - ref_f0).max() / scale, 0, 7)

    def test_heh_vs_fci(self):
        # EOM-CCSD is exact for two electrons. With a density-fitted SCF, the Fock
        # matrix and the CCSD integrals come from the same fitted Hamiltonian, which
        # FCI then diagonalizes.
        mol = gto.M(atom='He 0 0 0; H 0 0 1.46', charge=1, basis='6-31g**', verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
        eom = _setup(mf)
        self.assertIsInstance(eom._cc, dfccsd.RCCSD)
        exci, m2_0f, m2_f0, delta2, _ = eom.two_photon_absorption()
        exci3, m3_0f, m3_f0, delta3, _ = eom.three_photon_absorption()
        self.assertAlmostEqual(abs(exci3 - exci).max(), 0, 12)

        mu = eom_rccsd_2pa.dipole_integrals(eom)[0]
        mo = mf.mo_coeff
        norb = mo.shape[1]
        h2 = fci.direct_spin1.absorb_h1e(mo.T.dot(mf.get_hcore()).dot(mo), mf.with_df.ao2mo(mo),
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
            m = -np.einsum('bn,an,n->ab', dip[:, f], dip[:, :, 0], 1 / (e - exci[k] / 2))
            m = m + m.T
            s = np.einsum('ab,cd->abcd', m2_0f[k], m2_f0[k])
            s_ref = np.einsum('ab,cd->abcd', m, m)
            self.assertAlmostEqual(abs(s - s_ref).max() / abs(s_ref).max(), 0, 6)
            self.assertAlmostEqual(delta2['linear'][k] / eom_rccsd_2pa.tpa_strength(m, m), 1, 6)

            w = exci[k] / 3
            m = np.einsum('cn,n,bnm,m,am->abc', dip[:, f], 1 / (e - 2 * w), dip, 1 / (e - w),
                          dip[:, :, 0])
            m = sum(m.transpose(p) for p in itertools.permutations(range(3)))
            s = np.einsum('abc,def->abcdef', m3_0f[k], m3_f0[k])
            s_ref = np.einsum('abc,def->abcdef', m, m)
            self.assertAlmostEqual(abs(s - s_ref).max() / abs(s_ref).max(), 0, 6)
            self.assertAlmostEqual(delta3['linear'][k] / eom_rccsd_3pa.tpa3_strength(m, m), 1, 6)

    def test_vs_conventional(self):
        # The fitting error of the default JK-fitting basis (def2-universal-jkfit
        # here) is about 1e-4 relative for this molecule
        eom = eoms[None]
        mf_conv = scf.RHF(mol).run(conv_tol=1e-12)
        ref = rccsd.RCCSD(mf_conv)
        ref.conv_tol = 1e-12
        ref.conv_tol_normt = 1e-10
        ref.kernel()
        ref = eom_rccsd_3pa.EOMEESinglet3PA(ref)
        ref.conv_tol = 1e-11
        ref.tpa_conv_tol = 1e-10
        ref.kernel(nroots=2)
        exci, _, _, delta2, _ = eom.two_photon_absorption()
        exci_ref, _, _, delta2_ref, _ = ref.two_photon_absorption()
        delta3 = eom.three_photon_absorption()[3]
        delta3_ref = ref.three_photon_absorption()[3]
        self.assertAlmostEqual(abs(exci / exci_ref - 1).max(), 0, 3)
        for p in eom_rccsd_2pa.POLARIZATIONS:
            self.assertAlmostEqual(abs(delta2[p] / delta2_ref[p] - 1).max(), 0, 3)
        self.assertAlmostEqual(abs(delta3['linear'] / delta3_ref['linear'] - 1).max(), 0, 3)


if __name__ == '__main__':
    print('Full Tests for EOM-EE-CCSD two- and three-photon absorption with density fitting')
    unittest.main()
