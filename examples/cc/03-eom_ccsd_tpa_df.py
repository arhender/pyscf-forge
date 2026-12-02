#!/usr/bin/env python

'''
Two- and three-photon absorption of EOM-EE-CCSD singlet states with
density-fitted CCSD (pyscf.cc.dfccsd.RCCSD), and the choice of auxiliary basis.

pyscf.cc.dfccsd fits only the vvvv integrals. The EOM object stores the fitted
vvvv when it fits in memory (eom.cache_df_vvvv), so that the response equations
are not slowed down by rebuilding it.
'''

from pyscf import gto, scf, cc, df
from pyscf.data import nist
from pyscf.cc.eom_rccsd_3pa import EOMEESinglet3PA

mol = gto.M(
    atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    basis='cc-pvdz', verbose=3)


def run(mycc):
    mycc.kernel()
    eom = EOMEESinglet3PA(mycc)
    eom.kernel(nroots=2)
    exci, _, _, delta2, _ = eom.two_photon_absorption()
    delta3 = eom.three_photon_absorption()[3]
    return exci * nist.HARTREE2EV, delta2['linear'], delta3['linear']


# With a density-fitted SCF, cc.CCSD returns dfccsd.RCCSD, which reuses the SCF's
# auxiliary basis (here cc-pVDZ-JKFIT)
mf = scf.RHF(mol).density_fit().run()
mycc = cc.CCSD(mf, frozen=1)
print('auxiliary basis:', mycc.with_df.auxbasis)
results = {'cc-pvdz-jkfit': run(mycc)}

# Any auxiliary basis can be set through with_df. The MP2-fitting basis
# cc-pVDZ-RI is the default of dfccsd.RCCSD on a conventional SCF. It is
# smaller than cc-pVDZ-JKFIT, and for this molecule its fitting errors in the
# excitation energies and in the 2PA and 3PA strengths are more than ten times
# larger.
for auxbasis in ('cc-pvdz-ri', 'cc-pvtz-ri'):
    mycc = cc.CCSD(mf, frozen=1)
    mycc.with_df = df.DF(mol, auxbasis=auxbasis)
    results[auxbasis] = run(mycc)

# Conventional CCSD for comparison
results['conventional'] = run(cc.CCSD(scf.RHF(mol).run(), frozen=1))

print('auxiliary basis   Omega (eV)          delta_2PA,lin (a.u.)   delta_3PA,lin (a.u.)')
for auxbasis, (exci, delta2, delta3) in results.items():
    print('%-16s  %8.4f %8.4f  %10.4f %10.4f  %10.2f %10.2f' % (auxbasis, *exci, *delta2, *delta3))
