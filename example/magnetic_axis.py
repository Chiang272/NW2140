import numpy as np
import pandas as pd
import math as ma
import os
#import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import Axes3D
#from sympy import *
#import scipy.special as sp
#from matplotlib.pyplot import MultipleLocator
import csv
import NYC_tool.tool as NYC
import pyscf.gto 
import pyscf.scf
import pyscf.mcscf
import pyscf.fci
import pyscf.mp



data = """
H 0 0 0
B 0.227416  0.587394  0.776692
B 0.016970  0.795079 -0.606269
B -0.973650  0.151056  0.170845
 Cu   -3.9041318    2.5125522    9.3932559
 Cl   -2.9506074    6.5478022   12.1267114
 Cl   -4.6887446    6.0417715    6.0195035
  O   -3.5656676    4.0684925   10.5364137
  O   -4.1085705    3.8654271    7.9961705
  O   -3.2092721    8.7383555   10.0906988
  O   -4.3477987    8.5515820    7.6544834
  N   -4.4623281    0.9355478    8.2303714
  N   -3.9926778    1.2348205   10.9680185
  N   -1.8392504    1.7021678    9.1411682
  C   -4.1968331    6.1987983    7.6738503
  C   -4.5666713   -0.0653033   10.4842615
  H   -3.8522156   -0.7107280   10.3662618
  H   -5.1811416   -0.4149909   11.1484072
  C   -3.5242961    7.6164118    9.6929860
  C   -3.6576760    5.1809447    9.9137685
  C   -4.0042749    5.0631596    8.4330320
  C   -5.2993430    0.1272374    9.1666218
  H   -6.1422629    0.5803038    9.3250153
  H   -5.4904702   -0.7370978    8.7700158
  C   -3.4414068    6.4222755   10.4653096
  C   -4.0620850    7.4998424    8.2332765
  C   -4.8191073    1.7757605   12.0735908
  H   -5.7323542    1.8399119   11.7875143
  H   -4.7607100    1.1902702   12.8319426
  H   -4.4973132    2.6474874   12.3159535
  C   -3.2436849    0.1728339    7.8009800
  H   -3.1199414   -0.5894149    8.3880732
  H   -3.3767954   -0.1622897    6.9004200
  C   -5.2668218    1.3319271    7.0417982
  H   -4.7190860    1.8428095    6.4408716
  H   -5.5853891    0.5440423    6.5944233
  H   -6.0138097    1.8636848    7.3244164
  C   -1.9938508    1.0403298    7.8341804
  H   -2.0499964    1.7128976    7.1372493
  H   -1.2149140    0.4899290    7.6576651
  C   -1.6467731    0.7520659   10.2604357
  H   -1.8289520   -0.1503938    9.9551306
  H   -0.7255180    0.7879796   10.5621440
  C   -2.5778304    1.0970979   11.4196819
  H   -2.2889059    1.9292819   11.8258330
  H   -2.5228187    0.4009555   12.0928193
  C   -0.8113988    2.7488495    9.1111496
  H   -0.7623400    3.1732032    9.9711774
  H    0.0383925    2.3560472    8.8990822
  H   -1.0386756    3.4011745    8.4439605
"""
lines = data.strip().split("\n")

atoms, coords = NYC.parse_structure(lines)
print(data)
print("Atoms:", atoms)
print("Coordinates array:\n", coords)



geo = coords

xyz = np.diag((1,1,1))
#print(xyz)


Rx = NYC.rotation_matrix_from_vectors(geo[1],xyz[0])
#Ry = rotation_matrix_from_vectors(A[1],xyz[1])
#Rz = rotation_matrix_from_vectors(A[2],xyz[2])

#print(Rx@A[0])

geo_x = geo@Rx.T 
Ry = NYC.rotation_matrix_from_vectors(geo_x[2],xyz[1])

geo_y = geo_x@Ry.T 


#print(geo_y)

Rz = NYC.rotation_matrix_from_vectors(geo_y[3],xyz[2])
geo_z = geo_y@Rz.T

#print(geo_z)
print("Ry=")
#print(Ry)

#exit()

geo_z = np.round(geo_z,5)

answer = NYC.format_structure(atoms, geo_z)


print(answer)

NYC.save_structure("Cu1_5o9e_bp86_g_5.xyz",atoms, geo_z)

