#!/usr/bin/env python

'''
Excited-state gradients, relaxed densities and dipole moments from BSE@G0W0
(pyscf.grad.bse, pyscf.grad.bse_qp; C. Holzer, arXiv:2611.12617).

Two levels of theory are available:
  * fixed quasiparticle corrections (default; any GW flavour that keeps the Kohn-Sham orbitals);
  * qp_response = True: the derivative of the quasiparticle corrections is included as well,
    for contour-deformation G0W0 (pyscf.gw.gw_cd_lowmem.GWCDLowMem, pyscf.gw.gw_cd.GWCD) or
    evGW/evGW0 (pyscf.gw.evgw_cd.EVGWCD).

BSE eigenvectors must be tightly converged for gradients and relaxed densities:
bse.residue_thresh is a threshold on the squared residual norm.
'''

from pyscf import gto, dft
from pyscf.gw.gw_cd_lowmem import GWCDLowMem
from pyscf.gw.evgw_cd import EVGWCD
from pyscf.gw.bse import BSE
from pyscf.gw.qp_shift import scissor_shift
from pyscf.grad import bse as bse_grad
from pyscf.geomopt.geometric_solver import optimize

mol = gto.M(atom='''
C   0.000000   0.000000  -0.528000
O   0.000000   0.000000   0.676000
H   0.000000   0.935000  -1.112000
H   0.000000  -0.935000  -1.112000''', basis='def2-svp', verbose=4)

mf = dft.RKS(mol, xc='pbe0')
mf.conv_tol = 1e-10
mf.kernel()

nocc = mol.nelectron // 2
gw = GWCDLowMem(mf)
gw.orbs = range(nocc - 4, nocc + 4)
gw.kernel()
scissor_shift(gw, inplace=True)   # rigid shift for orbitals outside gw.orbs

bse = BSE(gw)
bse.TDA = True
bse.nroot = 3
bse.residue_thresh = 1e-12
bse.kernel('s')

g = bse_grad.Gradients(bse, gw, state=1)
de_fixed = g.kernel()

g.qp_response = True
de_full = g.kernel()
print('Contribution of the quasiparticle corrections to the S1 gradient\n', de_full - de_fixed)

# Excited-state dipole moments (Debye); the relaxed one includes orbital relaxation (Z-vector)
# and, with qp_response, the response of the quasiparticle corrections.
print('S1 relaxed dipole   ', g.dip_moment(relaxed=True, verbose=0))
print('S1 unrelaxed dipole ', g.dip_moment(relaxed=False, verbose=0))
print('S0 dipole           ', mf.dip_moment(verbose=0))

# S1 geometry optimization; G0W0 is repeated at every geometry and the gradient includes the
# response of the corrections, so energies and gradients are consistent.
mol_eq = optimize(g.as_scanner(), maxsteps=50)
print(mol_eq.atom_coords(unit='Angstrom'))

# BSE@evGW: eigenvalue self-consistency removes the near-pole instabilities of G0W0
# corrections; converge evGW tightly for analytic gradients.
evgw = EVGWCD(mf)
evgw.orbs = range(nocc - 4, nocc + 4)
evgw.conv_tol = 1e-9
evgw.kernel()
bse = BSE(evgw)
bse.TDA = True
bse.nroot = 3
bse.residue_thresh = 1e-12
bse.kernel('s')
g = bse_grad.Gradients(bse, evgw, state=1)
g.qp_response = True
g.kernel()
print('S1 relaxed dipole (BSE@evGW)', g.dip_moment(verbose=0))
