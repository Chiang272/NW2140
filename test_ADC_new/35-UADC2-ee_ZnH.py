import numpy as np
import unittest
import pyscf.gto
import pyscf.scf
import NW2140.TMP
from pyscf import adc
from pyscf import scf



np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [ 
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]
]
mol.basis = 'def2-tzvp' #'6-31g'
#mol.basis = bse.get_basis('ano-rcc-vtzp',fmt='nwchem',header=False) #x2c-tzvpall-2c
mol.symmetry = False
mol.spin = 1
mol.charge = 0
mol.verbose = 1
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
#mf.max_cycle = 1
mf.kernel()
mf.analyze()

myadc = adc.ADC(mf)
myadc.method_type = "ee"
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=2)



interface = NW2140.TMP.PYSCF_ADC(mf,myadc,E,U,P,X)
interface.gtensor = True
interface.soc = 'bp'
interface.analyze_evec_soc = True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.1083915765 , 5)
        self.assertAlmostEqual(E[1],   0.1083915765 , 5)



        

    def test_prism(self):


        en_soc, properties = interface.kernel()

        self.assertAlmostEqual(en_soc[0], -1792.198977206082, 5)
        self.assertAlmostEqual(en_soc[1], -1792.198977206081, 5)
        self.assertAlmostEqual(en_soc[2], -1792.091274651248, 5)
        self.assertAlmostEqual(en_soc[3], -1792.091274651247, 5)
        self.assertAlmostEqual(en_soc[4], -1792.089880428562, 5)
        self.assertAlmostEqual(en_soc[5], -1792.089880428561, 5)



        g_factor = properties["g-factors"]
        self.assertAlmostEqual(g_factor[0], 1.985461, 5)
        self.assertAlmostEqual(g_factor[1], 1.985461, 5)
        self.assertAlmostEqual(g_factor[2], 2.002219, 5)


        


if __name__ == "__main__":
    print("ADC-ee test")
    unittest.main()