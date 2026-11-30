#!/usr/bin/env python

'''
Two-photon absorption of EOM-EE-CCSD singlet states (expectation-value
formulation): degenerate and non-degenerate photons, transition moments,
rotationally averaged strengths and cross sections.

Ref: K. D. Nanda and A. I. Krylov, J. Chem. Phys. 142, 064118 (2015)
'''

import numpy as np
from pyscf import gto, scf, cc
from pyscf.data import nist
from pyscf.cc.eom_rccsd_2pa import EOMEESinglet2PA

mol = gto.M(
    atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    basis='aug-cc-pvdz', verbose=4)
mf = scf.RHF(mol).run()
mycc = cc.RCCSD(mf, frozen=1).run()

eom = EOMEESinglet2PA(mycc)
eom.kernel(nroots=4)

# Degenerate photons, w_a = w_b = Omega/2. The CCSD Lambda equations and the
# left EOM eigenvectors are solved on the first call. The cross sections use a
# Lorentzian broadening of 0.1 eV (the gamma argument).
exci, m_0f, m_f0, delta, sigma = eom.two_photon_absorption()
print('Omega (eV)  delta_lin (a.u.)  delta_perp (a.u.)  delta_circ (a.u.)  sigma_lin (GM)')
for k, e in enumerate(exci):
    print('%9.4f  %16.4f  %17.4f  %17.4f  %14.4f' % (e * nist.HARTREE2EV, delta['linear'][k],
          delta['perpendicular'][k], delta['circular'][k], sigma['linear'][k]))

# M^{0<-f} and M^{f<-0} differ because Hbar is not Hermitian. Their product,
# not either tensor alone, gives the transition strength.
print('M^{f<-0} of state 2 (a.u.)\n', np.round(m_f0[1], 4))
print('M^{0<-f} of state 2 (a.u.)\n', np.round(m_0f[1], 4))

# Non-degenerate photons for state 2: one photon fixed at 3 eV, the other
# fixed by the resonance condition w_a + w_b = Omega
w = 3. / nist.HARTREE2EV
exci, m_0f, m_f0, delta, sigma = eom.two_photon_absorption(states=[1], frequencies=(w, None))
print('state 2, w_a = 3 eV: delta_lin = %.4f a.u.' % delta['linear'][0])
