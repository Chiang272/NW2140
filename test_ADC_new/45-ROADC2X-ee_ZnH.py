import numpy as np
import unittest
import pyscf.gto
import prism.interface
from pyscf import adc
from pyscf import scf
import NW2140.TMP


np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [ 
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]
]
mol.basis = 'def2-tzvp' #'6-31g'
mol.symmetry = False
mol.spin = 1
mol.charge = 0
mol.verbose = 1
mol.build()


mf = scf.RHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()
mf.analyze()

myadc = adc.ADC(mf)
myadc.method_type = "ee"
myadc.method = "adc(2)-X"
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=2)



interface = NW2140.TMP.PYSCF_ADC(mf,myadc,E,U,P,X)
interface.gtensor = True
interface.soc = 'bp'
interface.analyze_evec_soc = True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.0931623901, 5)
        self.assertAlmostEqual(E[1],   0.0931623901, 5)

    def test_prism(self):
        
        en_soc, properties = interface.kernel()

        self.assertAlmostEqual(en_soc[0], -1792.197377718859, 5)
        self.assertAlmostEqual(en_soc[1], -1792.197377718858, 5)
        self.assertAlmostEqual(en_soc[2], -1792.104892378461, 5)
        self.assertAlmostEqual(en_soc[3], -1792.104892378460, 5)
        self.assertAlmostEqual(en_soc[4], -1792.103516887015, 5)
        self.assertAlmostEqual(en_soc[5], -1792.103516887015, 5)

        g_factor = properties["g-factors"]
        self.assertAlmostEqual(g_factor[0], 1.980604, 5)
        self.assertAlmostEqual(g_factor[1], 1.980604, 5)
        self.assertAlmostEqual(g_factor[2], 2.002164, 5)


        


if __name__ == "__main__":
    print("ROADC-ee test")
    unittest.main()