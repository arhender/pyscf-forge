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

import unittest
import numpy as np
from pyscf import gto, dft
from pyscf.gw.evgw_cd import EVGWCD, get_sigma_diag
from pyscf.gw.evgw_fscd import EVGWFSCD
from pyscf.gw.gw_fscd import get_W_diag
from pyscf.gw.utils.ac_grid import _get_scaled_legendre_roots

ORBS = range(2, 8)


def setUpModule():
    global mol, mf
    mol = gto.M(atom='O 0 0 0.1; H 0 0.75 -0.45; H 0 -0.8 -0.5', basis='6-31g', verbose=0)
    mf = dft.RKS(mol, xc='pbe0')
    mf.conv_tol = 1e-12
    mf.kernel()


def tearDownModule():
    global mol, mf
    del mol, mf


class KnownValues(unittest.TestCase):
    def test_evgw_vs_fscd(self):
        # fsCD with polishing solves the same canonical-CD equations up to the treatment of
        # the static part (imaginary-axis W(i0) vs broadened W(0 + i eta)), an O(eta) effect
        # of about 1e-4 Ha here (eta = 1e-3); fsCD-evGW itself stalls at about 1e-7
        for W0 in (False, True):
            gw = EVGWCD(mf)
            gw.orbs = ORBS
            gw.W0 = W0
            gw.conv_tol = 1e-10
            gw.kernel()
            self.assertTrue(gw.converged)
            self.assertLess(gw.cycle, 20)
            ref = EVGWFSCD(mf)
            ref.orbs = ORBS
            ref.W0 = W0
            ref.conv_tol = 1e-7
            ref.kernel()
            self.assertAlmostEqual(abs(gw.mo_energy - ref.mo_energy).max(), 0, delta=3e-4)

    def test_one_cycle_is_g0w0(self):
        from pyscf.gw.gw_cd_lowmem import GWCDLowMem
        gw = EVGWCD(mf)
        gw.orbs = ORBS
        gw.max_cycle = 1
        gw.qpe_tol = 1e-12
        gw.kernel()
        ref = GWCDLowMem(mf)
        ref.orbs = ORBS
        ref.qpe_tol = 1e-12
        ref.kernel()
        self.assertAlmostEqual(abs(gw.mo_energy[list(ORBS)] - ref.mo_energy[list(ORBS)]).max(), 0, 9)

    def test_self_consistency(self):
        # the converged spectrum solves e_p = e^MF_p + sigma_p(e_p) with G and W built from it
        gw = EVGWCD(mf)
        gw.orbs = ORBS
        gw.conv_tol = 1e-11
        gw.qpe_tol = 1e-13
        gw.kernel()
        e = gw.mo_energy
        ef = gw.get_ef(mo_energy=e)
        freqs, wts = _get_scaled_legendre_roots(gw.nw)
        orbs = list(ORBS)
        nmo = e.size
        Wmn = get_W_diag(gw.Lpq, gw.nocc, e, freqs, [(orbs, slice(0, nmo))])[0]
        Wmn0 = get_W_diag(gw.Lpq, gw.nocc, e, [0.], [(orbs, slice(0, nmo))], eta=gw.eta)[0][0]
        for k, p in enumerate(orbs):
            sigma = get_sigma_diag(ef, e[p], p, e, e, gw.Lpq, gw.nocc, Wmn[:, k], Wmn0[k], freqs, wts, gw.eta).real
            res = e[p] - mf.mo_energy[p] - sigma - gw.vk[p, p] + gw.vxc[p, p]
            self.assertAlmostEqual(res, 0, 9)
        # scissor shift outside the window
        self.assertAlmostEqual(e[0] - mf.mo_energy[0], e[2] - mf.mo_energy[2], 12)
        self.assertAlmostEqual(e[-1] - mf.mo_energy[-1], e[7] - mf.mo_energy[7], 12)

    def test_continuity_at_pole(self):
        # Sigma^c_pp(omega) is continuous where omega crosses e_p (the evGW fixed point)
        gw = EVGWCD(mf)
        gw.orbs = ORBS
        gw.max_cycle = 1
        gw.kernel()
        e = mf.mo_energy
        ef = gw.get_ef(mo_energy=e)
        freqs, wts = _get_scaled_legendre_roots(gw.nw)
        p = 4
        nmo = e.size
        Wmn = get_W_diag(gw.Lpq, gw.nocc, e, freqs, [([p], slice(0, nmo))])[0][:, 0]
        Wmn0 = get_W_diag(gw.Lpq, gw.nocc, e, [0.], [([p], slice(0, nmo))], eta=gw.eta)[0][0, 0]
        s = [get_sigma_diag(ef, e[p] + d, p, e, e, gw.Lpq, gw.nocc, Wmn, Wmn0, freqs, wts, gw.eta).real
             for d in (-1e-9, 1e-9)]
        self.assertAlmostEqual(s[0], s[1], 6)


if __name__ == '__main__':
    print('Full tests for CD-evGW')
    unittest.main()
