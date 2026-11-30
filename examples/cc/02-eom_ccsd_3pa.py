#!/usr/bin/env python

'''
Three-photon absorption of EOM-EE-CCSD singlet states (expectation-value
formulation): degenerate and non-degenerate photons, transition moments,
rotationally averaged strengths and cross sections.

Refs:
    K. D. Nanda and A. I. Krylov, J. Chem. Phys. 142, 064118 (2015)
    P. Cronstrand, B. Jansik, D. Jonsson, Y. Luo and H. Agren, J. Chem. Phys.
    121, 9239 (2004)
'''

import numpy as np
from pyscf import gto, scf, cc
from pyscf.data import nist
from pyscf.cc.eom_rccsd_3pa import EOMEESinglet3PA

mol = gto.M(
    atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    basis='aug-cc-pvdz', verbose=4)
mf = scf.RHF(mol).run()
mycc = cc.RCCSD(mf, frozen=1).run()

eom = EOMEESinglet3PA(mycc)
eom.kernel(nroots=3)

# Degenerate photons, w_a = w_b = w_c = Omega/3. The CCSD Lambda equations and
# the left EOM eigenvectors are solved on the first call. The cross sections use
# a Lorentzian broadening of 0.1 eV (the gamma argument).
exci, m_0f, m_f0, delta, sigma = eom.three_photon_absorption()
print('Omega (eV)  delta_lin (a.u.)  sigma_lin (cm^6 s^2)')
for k, e in enumerate(exci):
    print('%9.4f  %16.4f  %20.4e' % (e * nist.HARTREE2EV, delta['linear'][k], sigma['linear'][k]))

# M^{0<-f} and M^{f<-0} are rank-3 tensors (index a belongs to the photon at
# w_a); for degenerate photons they are fully symmetric.
print('M^{f<-0}_zzz, M^{0<-f}_zzz of state 1 (a.u.):', m_f0[0, 2, 2, 2], m_0f[0, 2, 2, 2])

# Non-degenerate photons for state 1: one photon fixed at 2 eV, the other two
# sharing the rest of the excitation energy
w = 2. / nist.HARTREE2EV
exci, m_0f, m_f0, delta, sigma = eom.three_photon_absorption(states=[0], frequencies=(w, None, None))
print('state 1, w_a = 2 eV: delta_lin = %.4f a.u.' % delta['linear'][0])

# The default 'mixed' scheme solves first-order left and right response
# equations (12 per state for degenerate photons). The 'right' scheme solves
# the second-order responses explicitly (18 per state) and gives the same
# moments to the solver tolerance.
_, m_0f_r, m_f0_r = eom.three_photon_absorption(states=[0], scheme='right')[:3]
_, m_0f, m_f0 = eom.three_photon_absorption(states=[0])[:3]
print('max difference between the schemes:', abs(m_f0_r - m_f0).max(), abs(m_0f_r - m_0f).max())

# The same object also computes two-photon absorption
exci, _, _, delta2, _ = eom.two_photon_absorption()
print('2PA delta_lin (a.u.):', np.round(delta2['linear'], 4))
