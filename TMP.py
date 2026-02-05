import sys
import os
import numpy as np

class flag:

    def __init__(self):

        # General info
        self.step_h_s = 0.001 
        self.powder = "LebedevGrid" #"REPULSION" #"gridpoints" #"LebedevGrid"

        ###Powder magnetization
        Bs_list = np.zeros(15)
        for i in range(15):
            H = i * 0.5
            Bs_list[i] = H
        self.Bs_powder_M = Bs_list 
        self.T_powder_M = np.array([1.8])

        ###Powder susceptibility
        T_list = np.zeros(21)
        for i in range(21):
            T = 14.75 * i + 5
            T_list[i]=T
        self.T_powder_chi = T_list
        self.Bs_powder_chi = np.array([0.1])

        ###Vector magnetization
        self.B_vec_M = np.array([0,0,1])
        Bs_list = np.zeros(15)
        for i in range(15):
            H = i * 0.5
            Bs_list[i] = H
        self.Bs_vec_M = Bs_list 
        self.T_vec_M = np.array([1.8])

        ###Tensor  susceptibility
        self.B_vec_chi = np.array([0,0,1])
        self.Bs_vec_chi = np.array([0.1])
        self.T_vec_chi = np.array([5,100,200,250])

        
















