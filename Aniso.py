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




def SUS(interface,en_soc, evec_soc, rdm, S_total, I_total,origin_type = 'charge'):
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

    M= (S*2.002319 + L ) #/2 #2 is Bohr magneton

    for I in range(15):
        H = I * 0.5
        #calculate numercial dE/dB 
        B = np.array([H,0,0])
        en_ze =  E_ze(B,en_soc,M)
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

        A1 = E_ze(B+h,en_soc,M)
        A2 = E_ze(B-h,en_soc,M)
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
        MMM = magnetization(H,B_vec,en_soc,M,T)
        print(H,"  ",MMM)

    data = np.genfromtxt("gridpoints.txt")
    phi, theta, weight = np.hsplit(data, 3) 

    for I in range(15):
        H = I * 0.5
        summation = 0
        for i in range(150):
            H_dir_x = np.sin(theta[i])*np.cos(phi[i])
            H_dir_y = np.sin(theta[i])*np.sin(phi[i])
            H_dir_z = np.cos(theta[i])
            B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
            B_vec = np.reshape(B_vec,3)
            #print(B_vec)
            summation += magnetization(H,B_vec,en_soc,M,T) * weight[i]
    
        print(H,"  ",summation)


    '''
    print("###################################")
    answer=np.zeros(15)
    for I in range(15):
        H = I * 0.5
        #print("H=",H)
        h= 0.01
        #print("h=",h)
        E_av = 0
        B = np.array([H-h,0,0])
        en_ze = E_ze(B,en_soc,M)
        Z = partial_function(en_ze,T)
        for i in range(n_micro_states):
            E_av += en_ze[i] * np.exp(-(en_ze[i]-en_ze[0])/(T*kb))/Z


        E_av_2 = 0
        B = np.array([H+h,0,0])
        en_ze = E_ze(B,en_soc,M)
        Z = partial_function(en_ze,T)
        for i in range(n_micro_states):
            E_av_2 += en_ze[i] * np.exp(-(en_ze[i]-en_ze[0])/(T*kb))/Z

        #print(E_av)
        #print(E_av_2)
        #print((E_av_2-E_av)/(h)*27/5.788381e-5)
        answer[I] = (E_av_2-E_av)/(2*h)*27/5.788381e-5
        print(H,"  ",answer[I])
    '''




def magnetization(B_s,B_vec,en_soc,M,T):
    B_vec = B_vec / np.linalg.norm(B_vec)
    kb = scipy.constants.k * 2.294e+17
    n_micro_states = len(en_soc)
    B = B_s * B_vec
    en_ze =  E_ze(B,en_soc,M)
    h_s = 0.01
    h=np.array([h_s,0,0])

    H1 = [i * (B_s + h_s) for i in B_vec]
    H2 = [i * (B_s - h_s) for i in B_vec]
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
    A1 = E_ze(H1,en_soc,M)
    A2 = E_ze(H2,en_soc,M)
    dE = np.zeros(n_micro_states)
    for i in range(n_micro_states):
        dE[i] = (A1[i]-A2[i]) / (2*h_s)
    #partial function
    Z = partial_function(en_ze,T)

    MM=0
    for i in range(n_micro_states):
        MM -= dE[i] * np.exp(-(en_ze[i]-en_ze[0])/(T*kb))/Z *27.2113862459817/5.7883817982e-5

    return MM
    

    







def f(x):
    return np.sin(x)



def E_ze(B,en_soc,M):
    B = np.array(B) 
    #B = B /10000 #Gauss to Telsa
    B = B *5.7883817982e-5/27.2113862459817#*2.14170097E-6# 2.14170097E-6=5.788e-5 (eV/T) * 0.0367493 (Eh/eV)               #/ (2.35051742e+5 ) Telsa to atomic unit from book
    H0 = np.diag(en_soc)
    Hze = np.einsum('k,kij->ij',B,M) 
    H_total = H0+Hze
    en_ze,evec_ze = np.linalg.eigh(H_total)

    return en_ze

def partial_function(en_ze,T):
    kb = scipy.constants.k * 2.294e+17
    
    Z=0
    ##print("en_ze=",en_ze)
    #print("final=")
    #print((en_ze[1]-en_ze[0] )/(T*kb)*4.3597482E-18)
    for i in range(len(en_ze)):
        Z += np.exp(-(en_ze[i]-en_ze[0])/(T*kb))

    return Z


