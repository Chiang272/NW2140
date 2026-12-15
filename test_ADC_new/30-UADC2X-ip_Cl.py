import unittest
import numpy as np
import pyscf.gto
import pyscf.scf
from pyscf import adc
from pyscf import scf
import NW2140.TMP


np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [
            ['Cl', (0.0, 0.0, 0.0)]]
mol.basis = 'def2-tzvp'
mol.symmetry = False
mol.spin = 0
mol.verbose = 1
mol.charge = -1
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
myadc.method_type = "ip"
myadc.method = "adc(2)-X"
myadc.conv_tol = 1e-12
myadc.tol_residual = 1e-6
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=6)

interface = NW2140.TMP.PYSCF_ADC(mf,myadc,E,U,P,X)
interface.soc = 'bp'
interface.analyze_evec_soc = True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.0994577602  , 5)
        self.assertAlmostEqual(E[1],   0.0994577602  , 5)
        self.assertAlmostEqual(E[2],   0.0994577602  , 5)
        self.assertAlmostEqual(E[3],   0.0994577602  , 5)
        self.assertAlmostEqual(E[4],   0.0994577602  , 5)
        self.assertAlmostEqual(E[5],   0.0994577602  , 5)



        

    def test_prism(self):

        en_soc, properties = interface.kernel()

        self.assertAlmostEqual(en_soc[0],      0.098079406984   , 5)
        self.assertAlmostEqual(en_soc[1],      0.098079406984   , 5)
        self.assertAlmostEqual(en_soc[2],      0.098079406989   , 5)
        self.assertAlmostEqual(en_soc[3],      0.098079406989   , 5)
        self.assertAlmostEqual(en_soc[4],      0.102214466669   , 5)
        self.assertAlmostEqual(en_soc[5],      0.102214466669   , 5)
  





        


if __name__ == "__main__":
    print("ADC-ip test")
    unittest.main()
