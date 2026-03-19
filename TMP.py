import sys
import os
import numpy as np

class flag:

    def __init__(self):

        # General info
        self.step_h_s = 0.001 
        self.powder = "LebedevGrid" #"REPULSION" #"gridpoints" #"LebedevGrid"

        ###MCD
        self.B_MCD = None
        self.T_NCD = None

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

    
    def osc_strength_general_2(self, interface, en, rdm_mo, S_total, ms_total, I_evec_soc=None, gs_index = 0):
        ncore = interface.ncore 
        dip_mom_ao = interface.dip_mom_ao
        mo_coeff = interface.mo
        nmo = interface.nmo
        ncas = interface.ncas
        dip_mom_mo = np.zeros_like(dip_mom_ao)
        n_states = len(en)
        n_micro_states = n_states
            
        #If spin-free:
        if I_evec_soc is None:
            I_total=np.arange(n_states)
            evec_soc = np.identity(n_states)
        else:
            I_total = I_evec_soc[0]
            evec_soc = I_evec_soc[1]

        # Transform dipole moments from AO to MO basis
        for d in range(dip_mom_ao.shape[0]):
            dip_mom_mo[d] = mo_coeff.T @ dip_mom_ao[d] @ mo_coeff


        # List to store Osc. Strength Values
        osc_total = []
        # Looping over CAS States
        dip_evec = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
        for I in range(n_micro_states):
            for J in range(n_micro_states):
                if J>=I:
                    #if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
                    #l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    #l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    #l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])
                    dip_evec[0,I,J] = np.einsum('pq,pq', dip_mom_mo[0], rdm_mo[i,j])
                    dip_evec[1,I,J] = np.einsum('pq,pq', dip_mom_mo[1], rdm_mo[i,j])
                    dip_evec[2,I,J] = np.einsum('pq,pq', dip_mom_mo[2], rdm_mo[i,j])
        dip_evec[0] = dip_evec[0] + np.conj(dip_evec[0]).T
        dip_evec[1] = dip_evec[1] + np.conj(dip_evec[1]).T
        dip_evec[2] = dip_evec[2] + np.conj(dip_evec[2]).T

        dip_evec_soc = np.einsum('ai,kib,bj->kaj',np.conj(evec_soc).T , dip_evec , evec_soc)

        for state in range(gs_index + 1, n_states):
            osc_x = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_soc[0,gs_index,state])*dip_evec_soc[0,gs_index,state])
            osc_y = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_soc[1,gs_index,state])*dip_evec_soc[1,gs_index,state])
            osc_z = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_soc[2,gs_index,state])*dip_evec_soc[2,gs_index,state])
            osc_total.append((osc_x + osc_y + osc_z).real)
        
        return osc_total, dip_evec_soc

        
class PYSCF_TMP:
    def __init__(self,mf):

        import prism.lib.logger as logger
        self.stdout = mf.stdout
        self.verbose = 4
        log = logger.Logger(self.stdout, self.verbose)
        self.log = log

        # General info
        self.e_tot = None
        # Unit conversions
        self.hartree_to_ev = 27.2113862459817
        self.hartree_to_inv_cm = 219474.63136314
        # Constants
        from pyscf import lib
        self.light_speed = lib.parameters.LIGHT_SPEED
        self.g_free_elec = 2.002319

        self.mo = None
        self.nmo = None
        self.mol = mf.mol
        from pyscf.x2c import x2c
        self.xmol, self.contr_coeff = x2c.X2C(mf.mol).get_xmol()


    def make_castype_rdm1s(self,wfn):

        h2ev = self.hartree_to_ev
        h2cm = self.hartree_to_inv_cm


        print("\nSummary of SOC results for")


        print("------------------------------------------------------------------------------------------------------------------")
        print("  State    Degen.        E(total)            dE(a.u.)        dE(eV)      dE(nm)       dE(cm-1)      Osc Str.  ")
        print("------------------------------------------------------------------------------------------------------------------")

        e_gs = self.e_tot[0]
        e_tot = self.e_tot

        n_states = len(e_tot)

        for p in range(n_states):
            deg = 1
            de = self.e_tot[p] - e_gs
            de_ev = de * h2ev
            de_cm = de * h2cm
            if p == 0 or abs(de) < 1e-5:
                print("%5d       %2d      %20.12f %14.8f %12.4f %12s %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, " ", de_cm, " "))
            else:
                de_nm = 10000000 / de_cm
                print("%5d       %2d      %20.12f %14.8f %12.4f %12.4f %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, de_nm, de_cm, "  "))

        print("----------------------------------------------------------------------------------------------------------------")


    
    def print_results(self):

        h2ev = self.hartree_to_ev
        h2cm = self.hartree_to_inv_cm


        print("\nSummary of SOC results for")


        print("------------------------------------------------------------------------------------------------------------------")
        print("  State    Degen.        E(total)            dE(a.u.)        dE(eV)      dE(nm)       dE(cm-1)      Osc Str.  ")
        print("------------------------------------------------------------------------------------------------------------------")

        e_gs = self.e_tot[0]
        e_tot = self.e_tot

        n_states = len(e_tot)

        for p in range(n_states):
            deg = 1
            de = self.e_tot[p] - e_gs
            de_ev = de * h2ev
            de_cm = de * h2cm
            if p == 0 or abs(de) < 1e-5:
                print("%5d       %2d      %20.12f %14.8f %12.4f %12s %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, " ", de_cm, " "))
            else:
                de_nm = 10000000 / de_cm
                print("%5d       %2d      %20.12f %14.8f %12.4f %12.4f %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, de_nm, de_cm, "  "))

        print("----------------------------------------------------------------------------------------------------------------")
















