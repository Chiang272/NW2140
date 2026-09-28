import sys
import os
import numpy as np
import prism.libsoc.general_somf
import prism.libsoc.magnetic
import csv
import pickle
import h5py
import time

def read_l1_ao(name):
    print("\nLoad l1_ao...")
    print("file name:" +name+ "\n")
    with h5py.File(name, "r") as f:
        l1_ao      = f["l1_ao"][:]


    return l1_ao



def collect_after_soc(interface, rdm_sf, en_soc, h_evec_soc, S):

    print("\nSave after SOC... as h5 file...")
    input_file = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    print("file name:"+input_file+ "_soc.h5\n")


    with h5py.File(input_file + "_soc.h5", "w") as f:
        f.create_dataset("rdm_sf", data=rdm_sf)
        f.create_dataset("en_soc", data=en_soc)
        f.create_dataset("h_evec_soc", data=h_evec_soc)
        f.create_dataset("S", data=S)
        f.create_dataset("mo", data=interface.mo)
        f.create_dataset("HSOC", data=interface.HSOC)
        f.create_dataset("en_sf", data=interface.en_sf)


def read_after_soc(sf_name):
    print("\nLoad after_soc...")
    print("file name:" +sf_name+ "\n")
    with h5py.File(sf_name, "r") as f:
        rdm_sf      = f["rdm_sf"][:]
        en_soc      = f["en_soc"][:]
        h_evec_soc  = f["h_evec_soc"][:]
        S           = f["S"][:]
        mo          = f["mo"][:]
        HSOC          = f["HSOC"][:]
        en_sf          = f["en_sf"][:]

    return rdm_sf, en_soc, h_evec_soc, S, mo,  HSOC, en_sf



def collect_mu(interface, Mu_sf, rdm_sf, en_soc, h_evec_soc, S):

    print("\nSave Mu... as h5 file...")
    input_file = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    print("file name:"+input_file+ "_Mu.h5\n")


    with h5py.File(input_file + "_Mu.h5", "w") as f:
        f.create_dataset("Mu_sf", data=Mu_sf)
        f.create_dataset("rdm_sf", data=rdm_sf)
        f.create_dataset("en_soc", data=en_soc)
        f.create_dataset("h_evec_soc", data=h_evec_soc)
        f.create_dataset("S", data=S)
        f.create_dataset("mo", data=interface.mo)
        f.create_dataset("HSOC", data=interface.HSOC)
        f.create_dataset("en_sf", data=interface.en_sf)

def read_mu(sf_name):
    print("\nLoad Mu...")
    print("file name:" +sf_name+ ".h5\n")
    with h5py.File(sf_name + ".h5", "r") as f:
        Mu_sf          = f["Mu_sf"][:]
        rdm_sf      = f["rdm_sf"][:]
        en_soc      = f["en_soc"][:]
        h_evec_soc  = f["h_evec_soc"][:]
        S           = f["S"][:]
        mo          = f["mo"][:]
        HSOC          = f["HSOC"][:]
        en_sf          = f["en_sf"][:]

    return Mu_sf, rdm_sf, en_soc, h_evec_soc, S, mo,  HSOC, en_sf

# magnetic dipole moment in microstates basis without spin-orbit coupling
def mag_dip_from_l1_ao(l1_ao, mo, rdm_sf, S):
    '''
    Calculate magnetic dipole moment matrix(L+geS) in microstates basis without spin-orbit coupling 
    ********
    INPUT:
    rdm_sf (np.array, nstate*nstate*nmo*nmo): spin free 1st rdm (without spin-orbit coupling)
    S (list): spin quantum number of each state without spin-orbit coupling
    origin_type (str or list, 3): origin_type for computing angular momentum. 

    OUTPUT:
    Mu_sf (np.array, n_micro_states*n_micro_states): magnetic dipole moment matrix
    '''

    g_free_elec = 2.002319

    #cput0 = (logger.process_clock(), logger.perf_counter())
    time_0 = time.time()

    print("Calculating magnetic dipole moment...")
    #mf = interface.mf
    #mo = interface.mo

    n_states = len(rdm_sf[0])
    
    # Calculate spin-free multiplicity
    multiplicity=[]
    for I in range(n_states):
        multiplicity.append(int(S[I]*2 + 1))
    
    # Calculate n_micro_states
    n_micro_states = sum(multiplicity)

    # Calculate quantum number of spin-orbit state
    ms_total = []
    S_total = []
    I_total = []
    for I in range(n_states):
        for i in range(multiplicity[I]):
            ms_total.append(S[I]-i)
            S_total.append(S[I])
            I_total.append(I)

    #contruct S matrix
    s_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')

    #Sz
    s_mat[2] = np.diag(ms_total)

    A = 0
    for I in range(n_states):
        Sz=np.arange(S[I],-S[I]-1,-1)
        C = []
        for J in range(len(Sz)-1):
            J += 1
            C.append(np.sqrt( (S[I]-Sz[J]) * (S[I]+Sz[J]+1)))
        C =np.array(C)

        #Sx
        Sx = C/2
        Sx = np.diag(Sx,1)
        Sx = Sx + Sx.T
        s_mat[0,A:A+multiplicity[I],A:A+multiplicity[I]]=Sx
        
        #Sy
        Sy = -C/2 * 1j
        Sy = np.diag(Sy,1)
        Sy = Sy - Sy.T
        s_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

    time_1 = time.time()

    ###L part########

    # AO -> MO basis:
    l1_mo = np.einsum('xpq,pi,qj->xij',l1_ao,mo,mo) 
    l_mat = np.zeros((3, n_micro_states, n_micro_states), dtype='complex')

    time_2 = time.time()
    

    I_tri, J_tri = np.triu_indices(n_micro_states)
    for I, J in zip(I_tri, J_tri):
        if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
            i = I_total[I]
            j = I_total[J]
            rdm_mo = rdm_sf[i,j]
            l_mat[0,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[0])
            l_mat[1,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[1])
            l_mat[2,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[2])

            l_mat[0,J,I] = np.conj(l_mat[0,I,J]).T
            l_mat[1,J,I] = np.conj(l_mat[1,I,J]).T
            l_mat[2,J,I] = np.conj(l_mat[2,I,J]).T

    time_3 = time.time()

    #calculate magnetic dipole moment (without spin-orbit coupling)
    Mu_sf = l_mat + s_mat * g_free_elec 
    #interface.log.timer0("total magnetic dipole calculation", *cput0)

    print ("   Total magnetic dipole calculation:   %f sec" % (time.time() - time_0))
    print ("   S part:   %f sec" % (time_1 - time_0))
    print ("   l_mo part:   %f sec" % (time_2 - time_1))
    print ("   L_mo part:   %f sec" % (time_3 - time_2))

    return Mu_sf

class MU_OBJECT:
    def __init__(self, Mu_sf, rdm_sf, en_soc, h_evec_soc, S, mo,  HSOC, en_sf):
        print("\nImport soc and mu object...")


        import prism.lib.logger as logger
        self.stdout = sys.stdout
        self.verbose = 4
        log = logger.Logger(self.stdout, self.verbose)
        self.log = log
        from pyscf.tools import molden
        self.molden = molden

        # General info
        # Unit conversions
        self.hartree_to_ev = 27.2113862459817
        self.hartree_to_inv_cm = 219474.63136314
        # Constants
        from pyscf import lib
        self.light_speed = lib.parameters.LIGHT_SPEED
        self.g_free_elec = 2.002319
        self.kb = 1.3806483e-23 / 4.3597447222060e-18 #(Eh/K)
        self.mu_B_Eh =  5.7883817982e-5 / self.hartree_to_ev  #Bohr magneton(Eh/T)
        self.mu_B_erg = 9.27401549e-21
        self.T_to_G = 10000
        self.NA = 6.0221367e23 # Avogadro constant

        #print soc energy
        self.print_results(en_soc)

        #Mu:
        self.Mu_sf = Mu_sf
        self.Mu = np.einsum('ai,kib,bj->kaj',np.conj(h_evec_soc).T, Mu_sf, h_evec_soc)
        self.mo = mo
        self.rdm_sf = rdm_sf
        self.en_soc = en_soc
        self.h_evec_soc = h_evec_soc
        self.S = S
        self.mo = mo
        self.HSOC = HSOC
        self.en_sf = en_sf

        #For gtensor
        self.gtensor = False
        self.gtensor_target_state = 1


        ## For magnetic susceptibility
        # For powder properties
        import pyscf.dft.LebedevGrid
        self.MakeAngularGrid_266 = pyscf.dft.LebedevGrid.MakeAngularGrid_266
        self.mag_av = False
        self.sus_av = False
        self.mag_vec = False
        self.sus_tensor = False

        self.step_h_s = 0.001 

        ####Powder magnetization
        Bs_list = []
        for i in range(15):
            H = i * 0.5
            Bs_list.append(H)

        self.Bs_powder_M = Bs_list 
        self.T_powder_M = [1.8]
        ###Powder susceptibility
        T_list = []
        for i in range(21):
            T = 14.75 * i + 5
            T_list.append(T)
        self.T_powder_chi = T_list
        self.Bs_powder_chi = [0.1]
        ###Vector magnetization
        self.B_vec_M = [0,0,1]
        self.Bs_vec_M = Bs_list 
        self.T_vec_M = [1.8]
        ###Tensor  susceptibility
        self.B_vec_chi = [0,0,1]
        self.Bs_vec_chi = [0.1]
        self.T_vec_chi = [5,100,200,250]

        ##Calculating result
        self.properties = {}  

    def kernel(self):
        import prism.libsoc.magnetic
        S = self.S
        Mu = self.Mu
        en_soc = self.en_soc
        h_evec_soc = self.h_evec_soc
        HSOC = self.HSOC
        en_sf = self.en_sf

        if self.gtensor:
            self.log.info("\nCalculating g-tensor...")
            target_state = self.gtensor_target_state
            if isinstance(target_state, int):
                target_state = [target_state]
            g_factor = []
            g_evector = []
            for I in target_state:
                g_fac, g_evec = prism.libsoc.magnetic.gtensor(self, S, Mu, target_index = I )
                g_factor.append(g_fac)
                g_evector.append(g_evec)
            self.properties["g-factors"] = g_factor
            self.properties["g-eigenvectors"] = g_evector

        #magnetic susceptibility
        if self.mag_av or  self.sus_av or  self.mag_vec or  self.sus_tensor:
            self.log.info("\nCalculating magnetic susceptibility or magnetization...")

            # Parameter
            h_s =self.step_h_s
            self.log.info("h_s= %.2f T" %(h_s))


            #Powder data information
            self.log.info("Import LebedevGrid in pyscf...")
            Powder_data_xyzw = self.MakeAngularGrid_266()
            self.log.info("Number of LebedevGrid point: %s" % len(Powder_data_xyzw))


            ###Powder magnetization
            if self.mag_av:
                Bs_list = self.Bs_powder_M
                T_list  = self.T_powder_M
                M_av_all = prism.libsoc.magnetic.powder_magnetization(self,Powder_data_xyzw,Bs_list,T_list,en_soc,Mu,h_s)

                self.properties["M_av"] = M_av_all


            ###Powder susceptibility
            if self.sus_av:
                Bs_list = self.Bs_powder_chi
                T_list  = self.T_powder_chi
                chi_av_all = prism.libsoc.magnetic.powder_susceptibility(self,Powder_data_xyzw,Bs_list,T_list,en_soc,Mu,h_s)

                self.properties["chi_av"] = chi_av_all


            ###Vector magnetization
            if self.mag_vec:
                B_vec = self.B_vec_M
                Bs_list = self.Bs_vec_M
                T_list  = self.T_vec_M
                M_xyz_all = prism.libsoc.magnetic.vector_magnetization(self,B_vec,Bs_list,T_list,en_soc,Mu,h_s)

                self.properties["M_xyz_all"] = M_xyz_all


            ###Tensor  susceptibility
            if self.sus_tensor:
                B_vec = self.B_vec_chi
                Bs_list = self.Bs_vec_chi
                T_list  = self.T_vec_chi
                chi_T_eval_all = prism.libsoc.magnetic.tensor_susceptibility(self,B_vec,Bs_list,T_list,en_soc,Mu,h_s)

                self.properties["chi_T_eval_all"] = chi_T_eval_all

        #Print result
        prism.libsoc.magnetic.print_mag_properties(self, self.properties)

        #For dAB in NW2140
        if  hasattr(self, "dAB") and self.dAB is True:
            import NW2140.st_transition
            self.log.info("\nCalculating Single-Triplet HSOC coupling...")
            NW2140.st_transition.dAB(self, S, HSOC, en_sf)


        #For g_minus calculation in NW2140
        if  hasattr(self, "g_minus") and self.g_minus is True:
            import NW2140.st_transition
            self.log.info("\nCalculating g_minus-tensor...")
            NW2140.st_transition.g_minus(self, S, Mu, en_soc)

        #For g_minus_general calculation in NW2140
        if  hasattr(self, "g_minus_general") and self.g_minus_general is True:
            import NW2140.st_transition
            self.log.info("\nCalculating g_minus-tensor in general...")
            NW2140.st_transition.g_minus_general(self, S, Mu, en_soc, h_evec_soc)

        
        
        
        return




    def print_results(self,en_soc):

        h2ev = self.hartree_to_ev
        h2cm = self.hartree_to_inv_cm


        print("\nSummary of SOC results ")


        print("------------------------------------------------------------------------------------------------------------------")
        print("  State    Degen.        E(total)            dE(a.u.)        dE(eV)      dE(nm)       dE(cm-1)      Osc Str.  ")
        print("------------------------------------------------------------------------------------------------------------------")

        e_gs = en_soc[0]
        e_tot = en_soc

        n_states = len(e_tot)

        for p in range(n_states):
            deg = 1
            de = e_tot[p] - e_gs
            de_ev = de * h2ev
            de_cm = de * h2cm
            if p == 0 or abs(de) < 1e-5:
                print("%5d       %2d      %20.12f %14.8f %12.4f %12s %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, " ", de_cm, " "))
            else:
                de_nm = 10000000 / de_cm
                print("%5d       %2d      %20.12f %14.8f %12.4f %12.4f %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, de_nm, de_cm, "  "))

        print("----------------------------------------------------------------------------------------------------------------")

