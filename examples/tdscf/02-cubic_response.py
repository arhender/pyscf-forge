#!/usr/bin/env python

'''
Second hyperpolarizability and three-photon absorption from TDDFT cubic response
(adiabatic, including the exchange-correlation kernels up to the fourth functional
derivative).

Only second-order response equations are solved (2n+2 rule); the three-photon transition
tensors are single residues of the cubic response function.

DFT cubic response needs fourth derivatives of the functional from libxc.  The libxc bundled
with the PyPI pyscf wheel is built with up to third derivatives, so for DFT a libxc compiled
with MAXORDER=4 is required (HF references work with any build).

Refs: B. Jansik, P. Salek, D. Jonsson, O. Vahtras, H. Agren, J. Chem. Phys. 122, 054107 (2005)
      E. Cronstrand, P. Norman, Y. Luo, H. Agren, J. Chem. Phys. 121, 2020 (2004)
'''

from pyscf import gto, dft
from pyscf.tdscf.quadratic_response import QRTDDFT, gamma_parallel

mol = gto.M(
    atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    basis='aug-cc-pvdz', verbose=4)
mf = dft.RKS(mol, xc='pbe0').run()

qr = QRTDDFT(mf)
# qr.hyperkernel (default True) includes the third and fourth functional derivatives of the
# XC energy.  They are needed for agreement with finite-field derivatives; set it to False
# only to see their effect.

# static second hyperpolarizability gamma(0; 0, 0, 0), a (3, 3, 3, 3) array in a.u.
gamma0 = qr.second_hyperpolarizability()

# frequency-dependent processes at 1064 nm, gamma(-ws; w1, w2, w3) with ws = w1 + w2 + w3
w = 0.0428
gamma_thg = qr.second_hyperpolarizability(w, w, w)     # third-harmonic generation
gamma_dfwm = qr.second_hyperpolarizability(w, -w, w)   # degenerate four-wave mixing (Kerr index)

print('gamma_|| static       = %.1f a.u.' % gamma_parallel(gamma0))
print('gamma_|| DFWM 1064 nm = %.1f a.u.' % gamma_parallel(gamma_dfwm))
print('gamma_|| THG 1064 nm  = %.1f a.u.' % gamma_parallel(gamma_thg))

# degenerate three-photon absorption (w1 = w2 = w3 = Omega_N / 3) for the lowest singlet
# states.  Each state needs its own cubic response evaluation at its own frequencies, so the
# cost grows linearly with the number of states.
exci, tensors, delta = qr.three_photon_absorption(nstates=3)

# non-degenerate 3PA of the lowest state only (states are 0-based): one photon fixed at
# 0.1 a.u., the other two share Omega_N - 0.1 equally.  Frequencies near another excitation
# energy (or two-photon sums near one) make the result resonance-enhanced; the solver warns
# about them.
exci, tensors, delta = qr.three_photon_absorption(nstates=3, states=[0], frequencies=(0.1, None, None))
print('photon frequencies (a.u.):', qr.tpa3_frequencies[0])
