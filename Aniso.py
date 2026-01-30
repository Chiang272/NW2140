import sys
import os
import numpy as np
from functools import reduce
from pyscf.lib.parameters import LIGHT_SPEED
from pyscf.x2c import sfx2c1e
from pyscf.x2c import x2c
from sympy.physics.quantum.cg import CG
from pyscf.fci.direct_spin1 import trans_rdm1s
from prism import qd_nevpt2
from prism import nevpt2
import scipy



def print_matrix_fortran_style(mat, name="matrix"):
    mat = np.asarray(mat)
    nrow, ncol = mat.shape

    # header
    print(f"${name}")
    print(f"{nrow} {ncol}")

    # body
    for i in range(nrow):
        line = ""
        for j in range(ncol):
            line += f"{mat[i, j]: .14E} "
        print(line)




def SUS(interface,en_soc, evec_soc, rdm, S_total, I_total,HSOC, H_sf,origin_type = 'charge'):
    mf = interface.mf
    mo = interface.mo
    ncore = interface.ncore 
    n_states = len(rdm[0,0])
    n_micro_states = len(evec_soc)
    mo_coeff = interface.mo
    nmo = interface.nmo
    ncas = interface.ncas
    h2cm = interface.hartree_to_inv_cm
    
    # Calculate spin-free S
    S = np.zeros(n_states)
    for i in range(n_micro_states):
        I = I_total[i]
        S[I] = S_total[i]

    # Calculate spin-free multiplicity
    multiplicity=[]
    for I in range(n_states):
        multiplicity.append(int(S[I]*2 + 1))
    
    # Calculate ms_total
    ms_total = []
    for I in range(n_states):
        for i in range(multiplicity[I]):
            ms_total.append(S[I]-i)

    #contruct S matrix
    s_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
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
        #print(Sx)
        s_mat[0,A:A+multiplicity[I],A:A+multiplicity[I]]=Sx
        
        #Sy
        Sy = -C/2 * 1j
        Sy = np.diag(Sy,1)
        Sy = Sy - Sy.T
        s_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

    ###L part########
    if origin_type == 'charge':
        origin = [ 0, 0 ,0]
        total_charge = 0
        for atm in range(mf.mol.natm):
            origin += mf.mol.atom_coord(atm) * mf.mol.atom_charge(atm)
            total_charge += mf.mol.atom_charge(atm)
        origin = origin / total_charge
        print("origin=",origin)
        mf.mol.set_common_orig(origin)
    elif origin_type == 'atom1':
        print("origin=",mf.mol.atom_coord(0))
        mf.mol.set_common_orig(mf.mol.atom_coord(0))
    else:
        print("origin=",origin_type)
        mf.mol.set_common_orig(origin_type)
    l1_ao = 0 
    l1_ao += -1j * mf.mol.intor('cint1e_cg_irxp_sph', comp=3)#, hermi=1) #cint1e_cg_irxp_sph int1e_giao_irjxp_sph
    
    # AO -> MO basis:
    l1_mo = np.einsum('xpq,pi,qj->xij',l1_ao,mo,mo) 
    l_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            if J>=I:
                if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]

                    rdm_mo = np.zeros((nmo, nmo),dtype='complex')  # Reset RDM in MO Basis   
                    rdm_mo = rdm[0,i,j] + rdm[1,i,j]

                    l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])

    l_mat[0] = l_mat[0] + np.conj(l_mat[0]).T
    l_mat[1] = l_mat[1] + np.conj(l_mat[1]).T
    l_mat[2] = l_mat[2] + np.conj(l_mat[2]).T

    S = np.einsum('ai,kib,bj->kaj',np.conj(evec_soc).T , s_mat , evec_soc)
    L = np.einsum('ai,kib,bj->kaj',np.conj(evec_soc).T , l_mat , evec_soc)

    #print("S=")
    #print(S_old)
    #print("L=")
    #print(L_old)

    #from scipy.integrate import lebedev_rule
    #import scipy.integrate as integrate
    # Parameter
    T= 4
    #B = np.array([5000,0,0]) # Gauss
    kb = scipy.constants.k * 2.294e+17

    J= (S*2.002319 + L ) #/2 #2 is Bohr magneton
    #zero = en_soc[0]
    #for i in range(n_micro_states):
    #    en_soc[i] = (en_soc[i] - zero)

    B_s = 1
    B_vec1=np.array([1,0,0])
    B_unit = np.eye(3)
    chi = np.zeros((3,3))
    for k in range(3):
        for l in range(3):
            if k==l:
                B_k=B_unit[k]
                chi[k,k]= susceptibility(B_s,B_vec1,en_soc,J,T,dB_k=B_k) #* T
            
            else:
                B_k=B_unit[k]
                B_l=B_unit[l]
                chi[k,l]= susceptibility(B_s,B_vec1,en_soc,J,T,dB_k=B_k,dB_l=B_l) #* T



    print(chi)


    #from NW2140 import magnetic_properties
    #scan_H = np.array([1])
    #scan_T = np.array([4])
    #N_states = 6
    #mux = -J[0]
    #muy = -J[1]
    #muz = -J[2]
    #ZERO = H_sf[0,0]
    #H_sf = (H_sf - ZERO *np.eye(6)) * 219474.63136314
    #print(H_sf)
    #HSOC = (HSOC) * 219474.63136314
    #SO_perturbed_matrix = H_sf + HSOC
    #magnetic_properties.compute_average_susceptibility(N_states, scan_H, scan_T, mux, muy, muz, SO_perturbed_matrix, type_of_func = "susceptibility")
    #magnetic_properties.compute_susceptibility_tensor(N_states, scan_H, H_direction, scan_T, mux, muy, muz, SO_perturbed_matrix)  
    #exit()


    data = np.genfromtxt("gridpoints.txt")
    phi, theta, weight = np.hsplit(data, 3) 
    #B_vec1 = np.array([1,0,0])
    B_vec2 = np.array([1,0,0])
    
    chi_av=0
    for i in range(150):
        H_dir_x = np.sin(theta[i])*np.cos(phi[i])
        H_dir_y = np.sin(theta[i])*np.sin(phi[i])
        H_dir_z = np.cos(theta[i])
        B_vec1 = np.array([H_dir_x, H_dir_y, H_dir_z])
        B_vec1 = np.reshape(B_vec1,3)
        #M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]

        h_s = 0.01

        chi_av += susceptibility(B_s,B_vec1,en_soc,J,T,dB_k=B_vec1) * weight[i]
    
    print(chi_av*T)


    print("powder_M:")
    for I in range(15):
        H = I * 0.5
        M_av = 0
        for i in range(150):
            H_dir_x = np.sin(theta[i])*np.cos(phi[i])
            H_dir_y = np.sin(theta[i])*np.sin(phi[i])
            H_dir_z = np.cos(theta[i])
            B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
            B_vec = np.reshape(B_vec,3)
            #print(B_vec)
            M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]
    
        print(H,"  ",M_av)
    print("My MMMM:")
    H = 1
    B_vec = np.array(([1,0,0]))
    #print(magnetization(H,B_vec,en_soc,J,T,dB_k=np.array([1,0,0])))
    #print(magnetization(H,B_vec,en_soc,J,T,dB_k=np.array([0,1,0])))
    #print(magnetization(H,B_vec,en_soc,J,T,dB_k=np.array([0,0,1])))

    
    from NW2140 import magnetic_properties
    scan_H = np.array([1])
    scan_T = np.array([4])
    H_direction=np.array(([1,0,0]))
    N_states = 6
    mux = -J[0]
    muy = -J[1]
    muz = -J[2]
    ZERO = H_sf[0,0]
    H_sf = (H_sf - ZERO *np.eye(6)) * 219474.63136314
    HSOC = (HSOC) * 219474.63136314
    SO_perturbed_matrix = H_sf + HSOC
    magnetic_properties.compute_magnetization_vector(N_states, scan_H, H_direction, scan_T, mux, muy, muz, SO_perturbed_matrix)
    magnetic_properties.compute_average_susceptibility(N_states, scan_H, scan_T, mux, muy, muz, SO_perturbed_matrix, type_of_func = "susceptibility")
    magnetic_properties.compute_susceptibility_tensor(N_states, scan_H, H_direction, scan_T, mux, muy, muz, SO_perturbed_matrix) 
    magnetic_properties.compute_average_magnetization(N_states, scan_H, scan_T, mux, muy, muz, SO_perturbed_matrix, type_of_func = "magnetization")
    exit()



    for I in range(15):
        H = I * 0.5
        #calculate numercial dE/dB 
        B = np.array([H,0,0])
        en_ze =  E_ze(B,en_soc,J)
        h_s = 0.01
        h=np.array([h_s,0,0])
        '''
        A1 = E_ze(B+h,en_soc,M)
        A2 = E_ze(B-h,en_soc,M)
        A3 = E_ze(B+2*h,en_soc,M)
        A4 = E_ze(B-2*h,en_soc,M)

        dE = np.zeros(n_micro_states)
        for i in range(n_micro_states):
            dE[i] =  4 * ( A1[i] - A2[i] ) / (2*h_s) 
            dE[i] -=  ( A3[i] - A4[i]) / (4*h_s) 
            dE[i] = dE[i] /3

            dE[i] = (A1[i]-A2[i]) / (2*h_s)

        print(dE)
        '''

        A1 = E_ze(B+h,en_soc,J)
        A2 = E_ze(B-h,en_soc,J)
        dE = np.zeros(n_micro_states)
        for i in range(n_micro_states):
            dE[i] = (A1[i]-A2[i]) / (2*h_s)

        #partial function
        Z = partial_function(en_ze,T)
    
        MM=0
        for i in range(n_micro_states):
            MM -= dE[i] * np.exp(-(en_ze[i]-en_ze[0])/(T*kb))/Z *27.2113862459817/5.7883817982e-5

        #print("MM=")
        print(H,"  ",MM)

        
    print("WWwWWWWWWWWWW")
    for I in range(15):
        H = I * 0.5
        B_vec = np.array([1,0,0])
        MMM = magnetization(H,B_vec,en_soc,J,T)
        print(H,"  ",MMM)
    print("XXXXXXXXXXXX")


    for I in range(15):
        H = I * 0.5
        M_av = 0
        for i in range(150):
            H_dir_x = np.sin(theta[i])*np.cos(phi[i])
            H_dir_y = np.sin(theta[i])*np.sin(phi[i])
            H_dir_z = np.cos(theta[i])
            B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
            B_vec = np.reshape(B_vec,3)
            #print(B_vec)
            M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]
    
        print(H,"  ",M_av)
    ##############
    print("!!!!!!!!!!!!!!!!!!")
    H = 1
    chi_av = 0
    M_av = 0
    for i in range(150):
        H_dir_x = np.sin(theta[i])*np.cos(phi[i])
        H_dir_y = np.sin(theta[i])*np.sin(phi[i])
        H_dir_z = np.cos(theta[i])
        B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
        B_vec = np.reshape(B_vec,3)
        #M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]

        h_s = 0.01

        M1_cm3T = magnetization(H+h_s,B_vec,en_soc,J,T) *9.27401549e-21*6.0221367e23/10000#*0.5585  #convert Bohr mageton to cm3T 
        M2_cm3T = magnetization(H-h_s,B_vec,en_soc,J,T) *9.27401549e-21*6.0221367e23/10000#*0.5585 
        chi = (M1_cm3T-M2_cm3T) / (2*h_s)
        chi_av += chi * weight[i]
    
    print("HHHHH")
    print(H," ",chi_av*T)

    print("AAAAA")
    h_s = 0.01
    H = 1
    M_av_1 = 0
    M_av_2 = 0
    for i in range(150):
        H_dir_x = np.sin(theta[i])*np.cos(phi[i])
        H_dir_y = np.sin(theta[i])*np.sin(phi[i])
        H_dir_z = np.cos(theta[i])
        B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
        B_vec = np.reshape(B_vec,3)
        M_av_1 += magnetization(H+h_s,B_vec,en_soc,J,T) * weight[i]
        M_av_2 += magnetization(H-h_s,B_vec,en_soc,J,T) * weight[i]

    M_av_1_cm3T = M_av_1 *9.27401549e-21*6.0221367e23/10000
    M_av_2_cm3T = M_av_2 *9.27401549e-21*6.0221367e23/10000

    chi_new = (M_av_1_cm3T-M_av_2_cm3T) / (2*h_s)

    print(H," ",chi_new*T)








def magnetization(B_s,B_vec,en_soc,J,T,dB_k=None):

    B_vec = B_vec / np.linalg.norm(B_vec)
    if dB_k is None:
        dB_k = B_vec
    else:
        dB_k = dB_k / np.linalg.norm(dB_k)

    kb = scipy.constants.k * 2.294e+17
    n_micro_states = len(en_soc)
    B_svec = B_s * B_vec
    en_ze =  E_ze(B_svec,en_soc,J)
    h_s = 0.01

    #B1 = [i * (B_s + h_s) for i in B_vec]
    #B2 = [i * (B_s - h_s) for i in B_vec]

    #B1 =[]
    #B2 =[]
    #for i in B_vec:
    #    B1.append(i * (B_s + h_s))
    #    B2.append(i * (B_s - h_s))
    B1 = B_svec + dB_k * h_s
    B2 = B_svec - dB_k * h_s

    '''
    A1 = E_ze(B+h,en_soc,M)
    A2 = E_ze(B-h,en_soc,M)
    A3 = E_ze(B+2*h,en_soc,M)
    A4 = E_ze(B-2*h,en_soc,M)
    dE = np.zeros(n_micro_states)
    for i in range(n_micro_states):
        dE[i] =  4 * ( A1[i] - A2[i] ) / (2*h_s) 
        dE[i] -=  ( A3[i] - A4[i]) / (4*h_s) 
        dE[i] = dE[i] /3
        dE[i] = (A1[i]-A2[i]) / (2*h_s)
    print(dE)
    '''
    A1 = E_ze(B1,en_soc,J)
    A2 = E_ze(B2,en_soc,J)
    dE = np.zeros(n_micro_states)
    for i in range(n_micro_states):
        dE[i] = (A1[i]-A2[i]) / (2*h_s)
    #partial function
    Z = partial_function(en_ze,T)

    MM=0
    for i in range(n_micro_states):
        MM -= dE[i] * np.exp(-(en_ze[i]-en_ze[0])/(T*kb))/Z *27.2113862459817/5.7883817982e-5

    return MM #in Bohr magneton unit
    

    
def susceptibility(B_s,B_vec1,en_soc,J,T,dB_k=None,dB_l=None):
    B_vec1 = B_vec1 / np.linalg.norm(B_vec1)
    dB_k = dB_k / np.linalg.norm(dB_k)
    kb = scipy.constants.k * 2.294e+17
    n_micro_states = len(en_soc)
    B_svec1 = B_s * B_vec1
    en_ze =  E_ze(B_svec1,en_soc,J)
    h_s = 0.01
    #h=np.array([h_s,0,0])

    #B1 = [i * (B_s + h_s) for i in B_vec]
    #B2 = [i * (B_s - h_s) for i in B_vec]


    #Set zero pint energy
    zero = en_soc[0]
    for i in range(n_micro_states):
        en_soc[i] = (en_soc[i] - zero)

    #same direction
    if dB_l is None:
        B1 =[]
        B2 =[]
        B3 =[]
        #for i in dB_k:
        #    B1.append(i * (B_s + h_s))
        #    B2.append(i * B_s)
        #    B3.append(i * (B_s - h_s))
        B1 = B_svec1 + dB_k * h_s
        B2 = B_svec1 
        B3 = B_svec1 - dB_k * h_s
        
        #for i in range(3):
        #    B1.append(B_svec1[i] + dB_k[i]*h_s )
        #    B2.append(B_svec1[i])
        #    B3.append(B_svec1[i]  - dB_k[i]*h_s)
    
        #print("B1=",B1)
        #print("B2=",B2)
        #print("B3=",B3)

    
        #print(en_soc)
        E_ze1 = E_ze(B1,en_soc,J)  #* 219474.63136314
        E_ze2 = E_ze(B2,en_soc,J)  #* 219474.63136314
        E_ze3 = E_ze(B3,en_soc,J)  #* 219474.63136314

        Z1 = partial_function_noshift(E_ze1,T)
        Z2 = partial_function_noshift(E_ze2,T)
        Z3 = partial_function_noshift(E_ze3,T)

        lnZ1 = np.log(Z1)
        lnZ2 = np.log(Z2)
        lnZ3 = np.log(Z3)

        d2lnZ = (lnZ1-2*lnZ2+lnZ3)/(h_s**2)
    
        chi = kb * T * d2lnZ * 27.2113862459817/5.7883817982e-5 * 9.27401549e-21*6.0221367e23/10000

        #chi_T = chi * T
        #print("H=",B_s)
        #print("chi_T=",chi_T)

        #dlnZdH = (lnZ1 - lnZ3)/(2*h_s)
        #test = kb * T * dlnZdH * 27.2113862459817/5.7883817982e-5
        #print(test)
        #dlnZdH = (lnZ1 - lnZ3)/(2*h_s)
        #k_b =  scipy.constants.k * 2.294e+17 # 0.69503877
        #B_2 = 4.66864374e-5*10000
        #test = k_b * T * dlnZdH * 27.2113862459817/5.7883817982e-5
        ##test = k_b * T * dlnZdH/B_2 # * 27.2113862459817/5.7883817982e-5
        #print("test=",test)
    else:
        B1 =[]
        B2 =[]
        B3 =[]
        B4 =[]
        #for i in dB_k:
        #    B1.append(i * (B_s + h_s))
        #    B2.append(i * B_s)
        #    B3.append(i * (B_s - h_s))
        
        B1 = B_svec1 + dB_k*h_s + dB_l*h_s
        B2 = B_svec1 + dB_k*h_s - dB_l*h_s
        B3 = B_svec1 - dB_k*h_s + dB_l*h_s
        B4 = B_svec1 - dB_k*h_s - dB_l*h_s

        E_ze1 = E_ze(B1,en_soc,J)  #* 219474.63136314
        E_ze2 = E_ze(B2,en_soc,J)  #* 219474.63136314
        E_ze3 = E_ze(B3,en_soc,J)  #* 219474.63136314
        E_ze4 = E_ze(B4,en_soc,J)  #* 219474.63136314

        Z1 = partial_function_noshift(E_ze1,T)
        Z2 = partial_function_noshift(E_ze2,T)
        Z3 = partial_function_noshift(E_ze3,T)
        Z4 = partial_function_noshift(E_ze4,T)
        

        lnZ1 = np.log(Z1)
        lnZ2 = np.log(Z2)
        lnZ3 = np.log(Z3)
        lnZ4 = np.log(Z4)

        d2lnZ = (lnZ1 - lnZ2 - lnZ3 + lnZ4)/(4*h_s**2)
    
        chi = kb * T * d2lnZ * 27.2113862459817/5.7883817982e-5 * 9.27401549e-21*6.0221367e23/10000







    return chi #cm3/mole

 

    









def E_ze(B,en_soc,J):
    B = np.array(B) 
    #B = B /10000 #Gauss to Telsa
    B = B *5.7883817982e-5/27.2113862459817#*2.14170097E-6# 2.14170097E-6=5.788e-5 (eV/T) * 0.0367493 (Eh/eV)               #/ (2.35051742e+5 ) Telsa to atomic unit from book
    H0 = np.diag(en_soc)
    Hze = np.einsum('k,kij->ij',B,J) 
    H_total = H0+Hze
    en_ze,evec_ze = np.linalg.eigh(H_total)

    return en_ze #Hartree

def partial_function(en_ze,T):
    kb = scipy.constants.k * 2.294e+17 #unit is Hartree/K
    
    Z=0
    ##print("en_ze=",en_ze)
    #print("final=")
    #print((en_ze[1]-en_ze[0] )/(T*kb)*4.3597482E-18)
    for i in range(len(en_ze)):
        Z += np.exp(-(en_ze[i]-en_ze[0])/(T*kb))

    return Z

def partial_function_noshift(en_ze,T):
    kb = scipy.constants.k * 2.294e+17 #unit is Hartree/K
    
    Z=0
    ##print("en_ze=",en_ze)
    #print("final=")
    #print((en_ze[1]-en_ze[0] )/(T*kb)*4.3597482E-18)
    for i in range(len(en_ze)):
        dE = (en_ze[i]) #*219474.63136314
        Z += np.exp(-dE/(T*kb))

    return Z

def partial_function_cm(en_ze,T):
    kb = 0.69503877 #Boltzmann constant cm-1K-1
    
    Z=0
    ##print("en_ze=",en_ze)
    #print("final=")
    #print((en_ze[1]-en_ze[0] )/(T*kb)*4.3597482E-18)
    for i in range(len(en_ze)):
        dE = (en_ze[i]) #*219474.63136314
        Z += np.exp(-dE/(T*kb))

    return Z


