#!/usr/bin/env python

'''
Second hyperpolarizability and three-photon absorption from the static-screened
Bethe-Salpeter equation (BSE@G0W0).

As in BSE quadratic response, the screened interaction W is kept fixed: the BSE hyperkernel
and all higher kernels are neglected, so only the kernel G with W(0) enters.  No published
BSE cubic-response reference exists to compare against; the implementation is checked against
finite-field derivatives of this fixed-W model.

Refs: N. Rauwolf, W. Klopper, C. Holzer, J. Chem. Phys. 160, 061101 (2024) (BSE response)
      B. Jansik, P. Salek, D. Jonsson, O. Vahtras, H. Agren, J. Chem. Phys. 122, 054107 (2005)
      (cubic response)
'''

from pyscf import gto, dft
from pyscf.gw.gw_ac import GWAC
from pyscf.gw.bse_qr import QRBSE, gamma_parallel

mol = gto.M(
    atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    basis='aug-cc-pvdz', verbose=4)
mf = dft.RKS(mol, xc='pbe0').run()

gw = GWAC(mf)
gw.kernel()

qr = QRBSE(gw)

# static second hyperpolarizability gamma(0; 0, 0, 0), a (3, 3, 3, 3) array in a.u.
gamma0 = qr.second_hyperpolarizability()

# degenerate four-wave mixing at 1064 nm, gamma(-w; w, -w, w)
w = 0.0428
gamma_dfwm = qr.second_hyperpolarizability(w, -w, w)

print('gamma_|| static       = %.1f a.u.' % gamma_parallel(gamma0))
print('gamma_|| DFWM 1064 nm = %.1f a.u.' % gamma_parallel(gamma_dfwm))

# degenerate three-photon absorption for the lowest singlet BSE states (one cubic response
# evaluation per state)
exci, tensors, delta = qr.three_photon_absorption(nstates=3)
