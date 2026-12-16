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
BSE@GW excited-state gradients and dipole moments (pyscf.grad.bse) against finite differences
of E_KS + Omega with the quasiparticle corrections held fixed.
'''

import unittest
import numpy as np
from pyscf import gto, scf, dft
from pyscf.gw.gw_ac import GWAC
from pyscf.gw.bse import BSE, bse_full_diagonalization
from pyscf.gw.qp_shift import scissor_shift
from pyscf.grad import bse as bse_grad

ATOM = 'O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5'


def setUpModule():
    global mol
    mol = gto.M(atom=ATOM, basis='6-31g', verbose=0, symmetry=False)


def tearDownModule():
    global mol
    del mol


def _mean_field(mol, xc=None, field=None, grid_level=4, dm0=None):
    if xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = grid_level
    # Omega is not variational in the orbitals: converge the orbital gradient tightly
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-10
    if field is not None:
        h1 = mf.get_hcore() + np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h1
    return mf.run(dm0)


def _bse_from_gw(mf, multi, tda, nroot=3, residue_thresh=1e-12):
    gw = GWAC(mf)
    gw.orbs = range(2, 8)
    gw.kernel()
    scissor_shift(gw, inplace=True)
    bse = BSE(gw)
    bse.TDA = tda
    bse.nroot = nroot
    # threshold on the squared residual norm; gradients need converged eigenvectors
    bse.residue_thresh = residue_thresh
    bse.kernel(multi)
    return gw, bse


def _total_energy(mol, xc, auxbasis, shift, multi, tda, omega_ref, field=None, grid_level=4, dm0=None):
    '''E_KS + Omega for the root closest to omega_ref, quasiparticle corrections fixed.'''
    mf = _mean_field(mol, xc, field, grid_level, dm0)
    nocc = mol.nelectron // 2
    B = bse_grad.build_ri(mol, auxbasis, mf.mo_coeff)[0]
    exci = bse_full_diagonalization(multi, np.array([nocc]), (mf.mo_energy + shift)[None], B[None], TDA=tda)[0]
    return mf.e_tot + exci[np.argmin(abs(exci - omega_ref))], mf.e_tot


def _fd4(f, h):
    return (-f(2 * h) + 8 * f(h) - 8 * f(-h) + f(-2 * h)) / (12 * h)


# one Cartesian component per atom (the molecule lies in the yz plane)
COMPONENTS = ((0, 2), (1, 1), (2, 2))


def _fd_gradient(mol, xc, g, multi, tda, omega_ref, components, h=1e-4):
    '''Central differences for the (atom, direction) pairs in components.'''
    shift = g.mo_energy - g._scf.mo_energy
    coords = mol.atom_coords()
    de = []
    for ia, x in components:
        def energy(d):
            c = coords.copy()
            c[ia, x] += d
            return _total_energy(mol.set_geom_(c, unit='Bohr', inplace=False), xc, g.auxbasis, shift,
                                 multi, tda, omega_ref, dm0=g._scf.make_rdm1())[0]
        de.append((energy(h) - energy(-h)) / (2 * h))
    return np.array(de)


class KnownValues(unittest.TestCase):
    def _check_gradient(self, xc, multi, tda, state, tol, components=COMPONENTS):
        mf = _mean_field(mol, xc)
        gw, bse = _bse_from_gw(mf, multi, tda)
        g = bse_grad.Gradients(bse, gw, state=state)
        de = g.kernel()
        ref = _fd_gradient(mol, xc, g, multi, tda, bse.exci[state - 1], components)
        self.assertAlmostEqual(abs(np.array([de[c] for c in components]) - ref).max(), 0, delta=tol)
        self.assertAlmostEqual(abs(de.sum(axis=0)).max(), 0, delta=tol)
        self.assertAlmostEqual(abs(de[:, 0]).max(), 0, 9)

    def test_grad_singlet_full_hf(self):
        self._check_gradient(None, 's', False, 2, 1e-7)

    def test_grad_triplet_tda_hf(self):
        self._check_gradient(None, 't', True, 1, 1e-7)

    def test_grad_singlet_tda_pbe0(self):
        # no grid response, as in pyscf.grad.tdrks
        self._check_gradient('pbe0', 's', True, 1, 2e-6, components=((1, 1),))

    def test_dipole_finite_field(self):
        # a field does not move the DFT grid, so a coarse grid suffices
        for xc, multi, tda, comps in ((None, 's', False, (1, 2)), ('pbe0', 't', False, (2,))):
            mf = _mean_field(mol, xc, grid_level=2)
            gw, bse = _bse_from_gw(mf, multi, tda)
            g = bse_grad.Gradients(bse, gw, state=1)
            dip = g.dip_moment(unit='au')
            dip0 = mf.dip_moment(unit='au', verbose=0)
            shift = g.mo_energy - mf.mo_energy
            ref = np.zeros(3)
            for x in comps:  # x vanishes by symmetry
                def domega(d):
                    f = np.zeros(3)
                    f[x] = d
                    e, e0 = _total_energy(mol, xc, g.auxbasis, shift, multi, tda, bse.exci[0], field=f, grid_level=2,
                                          dm0=mf.make_rdm1())
                    return e - e0
                ref[x] = -_fd4(domega, 5e-4)
            comps = list(comps)
            self.assertAlmostEqual(abs((dip - dip0 - ref)[comps]).max(), 0, delta=3e-7)
            # unrelaxed and relaxed densities carry one electron-hole pair: zero trace change
            s = mol.intor('int1e_ovlp')
            for relaxed in (True, False):
                dm = g.make_rdm1(relaxed=relaxed)
                self.assertAlmostEqual(np.einsum('ij,ji->', dm, s), mol.nelectron, 9)

    def test_memory_blocking(self):
        # max_memory below the current usage forces one auxiliary shell / function per block
        mf = _mean_field(mol)
        gw, bse = _bse_from_gw(mf, 's', False, nroot=2)
        ref = bse_grad.Gradients(bse, gw, state=2)
        ref.verbose = 0
        de_ref = ref.kernel()
        dip_ref = ref.dip_moment(unit='au', verbose=0)
        g = bse_grad.Gradients(bse, gw, state=2)
        g.verbose = 0
        g.max_memory = 1
        self.assertAlmostEqual(abs(g.kernel() - de_ref).max(), 0, 11)
        self.assertAlmostEqual(abs(g.dip_moment(unit='au', verbose=0) - dip_ref).max(), 0, 11)

    def test_auxbasis_mismatch(self):
        mf = _mean_field(mol)
        gw, bse = _bse_from_gw(mf, 's', False, nroot=1)
        g = bse_grad.Gradients(bse, gw, auxbasis='def2-svp-jkfit')
        with self.assertRaises(RuntimeError):
            g.dip_moment()

    def test_unconverged_amplitudes(self):
        mf = _mean_field(mol)
        gw, bse = _bse_from_gw(mf, 's', True, nroot=1, residue_thresh=1e-4)
        g = bse_grad.Gradients(bse, gw)
        with self.assertRaises(RuntimeError):
            g.dip_moment()

    def test_scanner_fixed_corrections(self):
        mf = _mean_field(mol)
        gw, bse = _bse_from_gw(mf, 's', True, nroot=2)
        g = bse_grad.Gradients(bse, gw, state=1)
        de = g.kernel()
        scanner = g.as_scanner(rerun_gw=False)
        e, de1 = scanner(mol.atom_coords(unit='Angstrom'))
        self.assertAlmostEqual(e, mf.e_tot + bse.exci[0], 8)
        self.assertAlmostEqual(abs(de1 - de).max(), 0, 7)

    def test_scanner_rerun_gw(self):
        mf = _mean_field(mol)
        gw, bse = _bse_from_gw(mf, 's', True, nroot=2)
        g = bse_grad.Gradients(bse, gw, state=1)
        de = g.kernel()
        scanner = g.as_scanner()
        # GW-AC quasiparticle energies at the edge of gw.orbs are sensitive to 1e-8 changes of
        # the orbitals, so the reference GW/BSE run uses the scanner's own mean field.
        for geom in (mol.atom_coords(unit='Angstrom'), ATOM.replace('0.75', '0.77')):
            e1, de1 = scanner(geom)
            bse1 = _bse_from_gw(scanner._scf, 's', True, nroot=2)[1]
            self.assertAlmostEqual(e1, scanner._scf.e_tot + bse1.exci[0], 8)
            self.assertAlmostEqual(abs(scanner.mo_energy - bse1.mo_energy[0]).max(), 0, 8)
        self.assertEqual(scanner.mol.atom_coords()[1, 1], scanner._scf.mol.atom_coords()[1, 1])
        self.assertEqual(de1.shape, de.shape)


if __name__ == '__main__':
    print('Full tests for BSE gradients and dipole moments')
    unittest.main()
