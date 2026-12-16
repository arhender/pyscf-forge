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
BSE@G0W0 and BSE@evGW gradients and dipole moments including the response of the
quasiparticle corrections (pyscf.grad.bse with qp_response, pyscf.grad.bse_qp) against finite
differences of E_KS + Omega with contour-deformation GW repeated at every geometry / field.
'''

import copy
import unittest
import numpy as np
from pyscf import gto, scf, dft
from pyscf.gw.gw_ac import GWAC
from pyscf.gw.gw_cd_lowmem import GWCDLowMem
from pyscf.gw.evgw_cd import EVGWCD
from pyscf.gw.bse import BSE, bse_full_diagonalization
from pyscf.gw.qp_shift import scissor_shift
from pyscf.grad import bse as bse_grad
from pyscf.grad import bse_qp

ATOM = 'O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5'
ORBS = range(2, 8)


def setUpModule():
    global mol
    mol = gto.M(atom=ATOM, basis='6-31g', verbose=0, symmetry=False)


def tearDownModule():
    global mol
    del mol


def _mean_field(mol, xc=None, field=None, dm0=None, grid_level=4):
    if xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = grid_level
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-10
    if field is not None:
        h1 = mf.get_hcore() + np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h1
    return mf.run(dm0)


def _gw(mf, kind='g0w0'):
    '''kind: 'g0w0' (GWCDLowMem), 'evgw', 'evgw0' (EVGWCD) or 'ac' (GWAC).'''
    if kind == 'ac':
        gw = GWAC(mf)
    elif kind == 'g0w0':
        gw = GWCDLowMem(mf)
    else:
        gw = EVGWCD(mf)
        gw.W0 = kind == 'evgw0'
        gw.conv_tol = 1e-12
    gw.orbs = ORBS
    gw.qpe_tol = 1e-13
    gw.kernel()
    scissor_shift(gw, inplace=True)
    return gw


def _bse(gw, multi, tda):
    bse = BSE(gw)
    bse.TDA = tda
    bse.nroot = 3
    bse.residue_thresh = 1e-14
    bse.kernel(multi)
    return bse


def _total_energy(mol, xc, auxbasis, multi, tda, omega_ref, field=None, dm0=None, grid_level=4, kind='g0w0'):
    '''E_KS + Omega with GW repeated, for the root closest to omega_ref.'''
    mf = _mean_field(mol, xc, field, dm0, grid_level)
    gw = _gw(mf, kind)
    B = bse_grad.build_ri(mol, auxbasis, mf.mo_coeff)[0]
    nocc = mol.nelectron // 2
    exci = bse_full_diagonalization(multi, np.array([nocc]), gw.mo_energy[None], B[None], TDA=tda)[0]
    return mf.e_tot + exci[np.argmin(abs(exci - omega_ref))], mf.e_tot


class KnownValues(unittest.TestCase):
    def _check_gradient(self, xc, multi, tda, components, tol, kind='g0w0', h=1e-4):
        mf = _mean_field(mol, xc)
        gw = _gw(mf, kind)
        bse = _bse(gw, multi, tda)
        g = bse_grad.Gradients(bse, gw, state=1)
        g.qp_response = True
        de = g.kernel()
        coords = mol.atom_coords()
        dm0 = mf.make_rdm1()
        for ia, x in components:
            es = []
            for d in (h, -h):
                c = coords.copy()
                c[ia, x] += d
                m = mol.set_geom_(c, unit='Bohr', inplace=False)
                es.append(_total_energy(m, xc, g.auxbasis, multi, tda, bse.exci[0], dm0=dm0, kind=kind)[0])
            self.assertAlmostEqual(de[ia, x], (es[0] - es[1]) / (2 * h), delta=tol)
        self.assertAlmostEqual(abs(de.sum(axis=0)).max(), 0, delta=tol)

    def test_grad_singlet_tda_hf(self):
        self._check_gradient(None, 's', True, ((0, 2), (1, 1), (2, 1)), 1e-7)

    def test_grad_triplet_full_pbe0(self):
        # no grid response of the exchange-correlation terms (as pyscf.grad.tdrks)
        self._check_gradient('pbe0', 't', False, ((1, 1),), 2e-6)

    def test_grad_evgw_singlet_full_hf(self):
        self._check_gradient(None, 's', False, ((0, 2), (1, 1)), 1e-7, kind='evgw')

    def test_grad_evgw0_singlet_tda_pbe0(self):
        self._check_gradient('pbe0', 's', True, ((1, 1),), 2e-6, kind='evgw0')

    def test_dipole_finite_field(self):
        for xc in (None, 'pbe0'):
            mf = _mean_field(mol, xc, grid_level=2)
            gw = _gw(mf)
            bse = _bse(gw, 's', False)
            g = bse_grad.Gradients(bse, gw, state=1)
            g.qp_response = True
            dip = g.dip_moment(unit='au', verbose=0) - mf.dip_moment(unit='au', verbose=0)
            h = 5e-4
            for x in (1, 2):
                def domega(d):
                    f = np.zeros(3)
                    f[x] = d
                    e, e0 = _total_energy(mol, xc, g.auxbasis, 's', False, bse.exci[0], field=f,
                                          dm0=mf.make_rdm1(), grid_level=2)
                    return e - e0
                ref = -(-domega(2 * h) + 8 * domega(h) - 8 * domega(-h) + domega(-2 * h)) / (12 * h)
                self.assertAlmostEqual(dip[x], ref, delta=3e-7)

    def test_sigma_c_partials(self):
        # analytic derivatives of the CD self-energy (G0W0 and evGW forms) against differences
        mf = _mean_field(mol, 'pbe0', grid_level=2)
        orbs = np.asarray(ORBS)
        rng = np.random.default_rng(3)
        for kind in ('g0w0', 'evgw'):
            gw = _gw(mf, kind)
            B = bse_grad.build_ri(mol, bse_grad._default_auxbasis(mf, gw), mf.mo_coeff)[0]
            model = bse_qp.SigmaModel(gw)
            # a generic frequency: at the evGW solution omega_p = E_p sits on the residue of p,
            # where Sigma^c has a kink of O(eta) (it cancels in the response, see bse_qp)
            om = gw.mo_energy[orbs] + 3e-3

            def sig(model, B, om):
                return bse_qp.sigma_c(model, B, orbs, om)
            h = 1e-4
            ds = bse_qp.sigma_c_domega(model, B, orbs, om)
            ref = (-sig(model, B, om + 2 * h) + 8 * sig(model, B, om + h)
                   - 8 * sig(model, B, om - h) + sig(model, B, om - 2 * h)) / (12 * h)
            self.assertAlmostEqual(abs(ds - ref).max(), 0, 8)
            # Z_p = 1 / (1 - dsigma/domega) in (0, 1) for these valence states
            self.assertTrue(np.all((ds < 0)))

            v = rng.uniform(.3, 1., len(orbs))
            val, g, dg, dw = bse_qp.sigma_c_partials(model, B, orbs, om, v)
            self.assertAlmostEqual(val, v.dot(sig(model, B, om)), 12)
            h = 1e-5
            dB = rng.standard_normal(B.shape)
            dB += dB.transpose(0, 2, 1)
            ref = (-v.dot(sig(model, B + 2 * h * dB, om)) + 8 * v.dot(sig(model, B + h * dB, om))
                   - 8 * v.dot(sig(model, B - h * dB, om)) + v.dot(sig(model, B - 2 * h * dB, om))) / (12 * h)
            self.assertAlmostEqual(np.sum(g * dB), ref, delta=1e-7 * abs(ref))
            if kind == 'evgw':   # separate energies in G and W
                de = rng.standard_normal(len(mf.mo_energy))
                for attr, d in (('e_g', dg), ('e_w', dw)):
                    mp, mm = copy.copy(model), copy.copy(model)
                    setattr(mp, attr, getattr(model, attr) + h * de)
                    setattr(mm, attr, getattr(model, attr) - h * de)
                    ref = (v.dot(sig(mp, B, om)) - v.dot(sig(mm, B, om))) / (2 * h)
                    self.assertAlmostEqual(d.dot(de), ref, delta=1e-6 * abs(ref))

    def test_fold_weights(self):
        mo_energy = np.array([-2., -1., -.5, -.3, .1, .2, .9, 1.5])
        mo_occ = np.array([2, 2, 2, 2, 0, 0, 0, 0])
        w = np.arange(1., 9.)
        wt = bse_qp.fold_weights(w, [2, 3, 4], mo_energy, mo_occ)
        self.assertAlmostEqual(abs(wt - [0, 0, 6, 4, 5 + 6 + 7 + 8, 0, 0, 0]).max(), 0, 12)
        self.assertAlmostEqual(wt.sum(), w.sum(), 12)

    def test_requires_contour_deformation(self):
        mf = _mean_field(mol)
        gw = _gw(mf, 'ac')
        bse = _bse(gw, 's', True)
        g = bse_grad.Gradients(bse, gw)
        g.qp_response = True
        with self.assertRaises(NotImplementedError):
            g.kernel()


if __name__ == '__main__':
    print('Full tests for BSE@G0W0 gradients with quasiparticle response')
    unittest.main()
