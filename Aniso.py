import sys
import os
import numpy as np
from functools import reduce
from pyscf.lib.parameters import LIGHT_SPEED
from pyscf.x2c import sfx2c1e
from pyscf.x2c import x2c
import pyscf.dft.LebedevGrid
from sympy.physics.quantum.cg import CG
from pyscf.fci.direct_spin1 import trans_rdm1s
#from prism import qd_nevpt2
#from prism import nevpt2
import scipy

def MCD(flag,interface,en_soc, evec_soc, rdm, S_total, I_total,origin_type = 'charge'):
    mf = interface.mf
    mo = interface.mo
    ncore = interface.ncore 
    n_states = len(rdm[0,0])
    n_micro_states = len(evec_soc)
    mo_coeff = interface.mo
    nmo = interface.nmo
    ncas = interface.ncas
    h2cm = interface.hartree_to_inv_cm
    dip_mom_ao = interface.dip_mom_ao
    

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



    #construct dipolemoment in spin-free basis
    dip_mom_mo = np.zeros_like(dip_mom_ao)
    for d in range(dip_mom_ao.shape[0]):
        dip_mom_mo[d] = mo_coeff.T @ dip_mom_ao[d] @ mo_coeff

    rdm_sf = rdm[0] + rdm[1]

    # Looping over CAS States
    dip_evec = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            if J>=I:
                if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
                    #l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    #l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    #l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])
                    dip_evec[0,I,J] = np.einsum('pq,pq', dip_mom_mo[0], rdm_sf[i,j])
                    dip_evec[1,I,J] = np.einsum('pq,pq', dip_mom_mo[1], rdm_sf[i,j])
                    dip_evec[2,I,J] = np.einsum('pq,pq', dip_mom_mo[2], rdm_sf[i,j])
    dip_evec[0] = dip_evec[0] + np.conj(dip_evec[0]).T
    dip_evec[1] = dip_evec[1] + np.conj(dip_evec[1]).T
    dip_evec[2] = dip_evec[2] + np.conj(dip_evec[2]).T

    #print("dip_evec=")
    print(dip_evec)

    dip_evec_soc = np.einsum('ai,kib,bj->kaj',np.conj(evec_soc).T , dip_evec , evec_soc)


    #print("dip_evec_soc=")
    #print(dip_evec_soc)
    #exit()



    # Parameter
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17 #unit is Hartree/K
    Mu = (S*2.002319 + L ) #/2 #2 is Bohr magneton
    print("Mu:",Mu.shape)
    B_s = flag.B_MCD #1##0.3 #0.0001/10000
    T = flag.T_MCD
    print("B_s=",B_s)
    print("T=",T)
    #Powder data information
    #print("Import LebedevGrid in pyscf...")
    #Powder_data_xyzw = pyscf.dft.LebedevGrid.MakeAngularGrid_266()
    #print("Number of LebedevGrid point:",len(Powder_data_xyzw))
    #powder_data = Powder_data_xyzw



    B_vec = np.array([1,0,0])
    #C,D,C1,D1 = MCD_vector(B_s,B_vec,T,en_soc,evec_soc,Mu,dip_evec_soc) #,m_LCP,m_RCP)
    #
    #print("C=",C)
    #print("D=",D)
    #print("C/D=",C/D)
    #
    #print("C1=",C1)
    #print("D1=",D1)
    #print("@@@@@@@@@@@@@@")
    C, D, C_xyz, D_xyz, en_ze_total  =MCD_vector_xyz(B_s,T,en_soc,evec_soc,Mu,dip_evec_soc)

    print("\n")
    for i in range(3):
        print("coordinate=", i)
        print("denze_"+str(i)+"=", (np.real(en_ze_total[i] - en_ze_total[i,0])) * 219474.63136314)
        print("C_"+str(i)+"=",C_xyz[i])
        print("\n")


    print("C=",C )#*2/B_s)
    print("D=",D)
    #print("C/D=",C/D)
    exit()


    exit()
    C_av = np.zeros(n_micro_states-1)
    D_av = np.zeros(n_micro_states-1)
    print("T=",T)
    print("B=",B_s)
    for i in range(len(powder_data)):
        B_vec = powder_data[i,0:3]
        B_vec = np.reshape(B_vec,3)
        weight = powder_data[i,3]

        C, D = MCD_vector(B_s,B_vec,T,en_soc,evec_soc,Mu,m_LCP,m_RCP)
        C_av += C * weight
        D_av += D * weight
    
    print("RESULT:")
    print(C_av)
    print(D_av)
    print("########")
    print(C_av/D_av)

    exit()
    en_ze, evec_ze = E_ze(B,en_soc,Mu)

    #Transfer evec_ze back in spinfree basis
    evec_ze_sfbasis = evec_soc @ evec_ze

    #define Zero point
    en_ze = en_ze - en_ze[0]*np.ones(len(en_ze))
    print(en_ze)
    print("!!!!!!!!!")
    # Transform dipole moments from AO to MO basis

    for d in range(dip_mom_ao.shape[0]):
        dip_mom_mo[d] = mo_coeff.T @ dip_mom_ao[d] @ mo_coeff

    # Construct RDM of ze
    #rdm_ze = np.zeros((n_micro_states,n_micro_states,nmo, nmo),dtype='complex')
    #rdm_sf = np.zeros((n_micro_states,n_micro_states,nmo, nmo),dtype='complex')

    #for K in range(n_micro_states):
    #    for state in range(K + 1, n_micro_states):
            # Reset final transformed RDM
    #        rdm_qd = np.zeros((nmo, nmo),dtype='complex')

            # Looping over states I,J
    #        for I in range(n_micro_states):
    #            for J in range(n_micro_states):
                    #if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
    #                i = I_total[I]
    #                j = I_total[J]
    #                rdm_mo = rdm[0,i,j] + rdm[1,i,j]
    #                rdm_sf[K,state] += rdm_mo
    #                rdm_ze[K,state] += np.conj(evec_ze_sfbasis)[I, state] * rdm_mo * evec_ze_sfbasis[J, K]
            
    #        rdm_ze[state,K] = np.conj(rdm_ze[K,state]).T
    #        rdm_sf[state,K] = np.conj(rdm_sf[K,state]).T



    m_LCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_LCP , evec_ze_sfbasis)
    m_RCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_RCP , evec_ze_sfbasis)

    print(m_LCP_ze.shape)
    print(m_RCP_ze.shape)


    #Build N
    N = np.zeros(n_micro_states)
    Z = partial_function(en_ze,T)

    for i in range(n_micro_states):
        N[i] = np.exp(-en_ze[i]/kb/T) / Z

    #A = np.abs(m_LCP_ze[0,1]) ** 2 - np.abs(m_RCP_ze[0,1]) ** 2
    #B = np.abs(m_LCP_ze[0,2]) ** 2 - np.abs(m_RCP_ze[0,2]) ** 2
    #C = np.abs(m_LCP_ze[0,3]) ** 2 - np.abs(m_RCP_ze[0,3]) ** 2
    #D = np.abs(m_LCP_ze[0,4]) ** 2 - np.abs(m_RCP_ze[0,4]) ** 2
    #print("A=",A)
    #print("B=",B)
    #print("C=",C)
    #print("D=",D)
    #print("B/C=", B/C)




def MCD_vector(B_s,B_vec,T,en_soc,evec_soc,Mu,dip_evec_soc):
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17
    n_micro_states = len(en_soc)
    B_vec = B_vec / np.linalg.norm(B_vec)

    
    #print("B_vec=",B_vec)
    #print("dB_k=",dB_k)


    B_svec = B_s * B_vec
    #B_svec = [0.3]
    en_ze, evec_ze = E_ze(B_svec,en_soc,Mu)

    #Transfer evec_ze back in spinfree basis
    evec_ze_sfbasis = evec_soc @ evec_ze

    #evec_ze_sfbasis = evec_soc
    #en_ze = en_soc
    #define Zero point
    en_ze = en_ze - en_ze[0]*np.ones(len(en_ze))
    print("splitting:")
    print(en_ze * 219474.63136314 )
    
    dip_evec_ze = np.einsum('ai,kib,bj->kaj',np.conj(evec_ze).T , dip_evec_soc , evec_ze)


    m_LCP_ze = dip_evec_ze[1] - 1j * dip_evec_ze[2]
    m_RCP_ze = dip_evec_ze[1] + 1j * dip_evec_ze[2]

    #m_LCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_LCP , evec_ze_sfbasis)
    #m_RCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_RCP , evec_ze_sfbasis)

    print("m_LCP_ze="),
    print(m_LCP_ze[0,3])

    print("m_RCP_ze[0,2]=")
    print(m_RCP_ze[0,3])

    #Build N
    N = np.zeros(n_micro_states)
    Z = partial_function(en_ze,T)

    for i in range(n_micro_states):
        N[i] = np.exp(-en_ze[i]/kb/T) / Z
    print("Boltzmann:")
    print(N)
    #exit()

    C = np.zeros(n_micro_states-1)
    D = np.zeros(n_micro_states-1)
    for I in range(n_micro_states-1):
        I += 1
        LCP_square = np.abs(m_LCP_ze[0,I]) ** 2
        RCP_square = np.abs(m_RCP_ze[0,I]) ** 2

        C[I-1] = (N[0]-N[I]) * (LCP_square - RCP_square)
        D[I-1] = (N[0]-N[I]) * (LCP_square + RCP_square)

    C1 = np.zeros(n_micro_states-2)
    D1 = np.zeros(n_micro_states-2)
    for I in range(n_micro_states-2):
        I += 2
        print("I=",I)
        LCP_square = np.abs(m_LCP_ze[1,I]) ** 2
        RCP_square = np.abs(m_RCP_ze[1,I]) ** 2

        C1[I-2] = (N[1]-N[I]) * (LCP_square - RCP_square)
        D1[I-2] = (N[1]-N[I]) * (LCP_square + RCP_square)

    

    return C, D, C1, D1



def MCD_vector_sph(B_s,B_vec,T,en_soc,evec_soc,Mu,dip_evec):
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17
    n_micro_states = len(en_soc)
    B_vec = B_vec / np.linalg.norm(B_vec)

    
    #print("B_vec=",B_vec)
    #print("dB_k=",dB_k)


    B_svec = B_s * B_vec
    #B_svec = [0.3]
    en_ze, evec_ze = E_ze(B_svec,en_soc,Mu)

    #Transfer evec_ze back in spinfree basis
    evec_ze_sfbasis = evec_soc @ evec_ze

    #evec_ze_sfbasis = evec_soc
    #en_ze = en_soc
    #define Zero point
    en_ze = en_ze - en_ze[0]*np.ones(len(en_ze))
    print("splitting:")
    print(en_ze *219474.6 )
    

    m_LCP = dip_evec[1] - 1j * dip_evec[2]
    m_RCP = dip_evec[1] + 1j * dip_evec[2]

    m_LCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_LCP , evec_ze_sfbasis)
    m_RCP_ze = np.einsum('ai,ib,bj->aj',np.conj(evec_ze_sfbasis).T , m_RCP , evec_ze_sfbasis)

    print("m_LCP_ze[0,2]="),
    print(np.abs(m_LCP_ze[0,2]))

    print("m_RCP_ze[0,2]=")
    print(np.abs(m_RCP_ze[0,2]))

    #Build N
    N = np.zeros(n_micro_states)
    Z = partial_function(en_ze,T)

    for i in range(n_micro_states):
        N[i] = np.exp(-en_ze[i]/kb/T) / Z
    print("Boltzmann:")
    print(N)
    #exit()

    C = np.zeros(n_micro_states-1)
    D = np.zeros(n_micro_states-1)
    for I in range(n_micro_states-1):
        I += 1
        LCP_square = np.abs(m_LCP_ze[0,I]) ** 2
        RCP_square = np.abs(m_RCP_ze[0,I]) ** 2

        C[I-1] = (N[0]-N[I]) * (LCP_square - RCP_square)
        D[I-1] = (N[0]-N[I]) * (LCP_square + RCP_square)

    C1 = np.zeros(n_micro_states-2)
    D1 = np.zeros(n_micro_states-2)
    for I in range(n_micro_states-2):
        I += 2
        LCP_square = np.abs(m_LCP_ze[1,I]) ** 2
        RCP_square = np.abs(m_RCP_ze[1,I]) ** 2

        C1[I-2] = (N[1]-N[I]) * (LCP_square - RCP_square)
        D1[I-2] = (N[1]-N[I]) * (LCP_square + RCP_square)


    return C, D, C1, D1




def MCD_vector_xyz(B_s,T,en_soc,evec_soc,Mu,dip_evec_soc):
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17
    n_micro_states = len(en_soc)
    #B_vec = B_vec / np.linalg.norm(B_vec)

    
    #print("B_vec=",B_vec)
    #print("dB_k=",dB_k)


    #B_svec = B_s * B_vec
    #B_svec = [0.3]
    en_ze_x, evec_ze_x = E_ze(B_s * np.array([1,0,0]),en_soc,Mu)
    en_ze_y, evec_ze_y = E_ze(B_s * np.array([0,1,0]),en_soc,Mu)
    en_ze_z, evec_ze_z = E_ze(B_s * np.array([0,0,1]),en_soc,Mu)

    en_ze_total = np.zeros((3,len(en_soc)))
    en_ze_total[0] = en_ze_x
    en_ze_total[1] = en_ze_y
    en_ze_total[2] = en_ze_z

    #Transfer evec_ze back in spinfree basis
    #evec_ze_sfbasis_x = evec_soc @ evec_ze_x
    #evec_ze_sfbasis_y = evec_soc @ evec_ze_y
    #evec_ze_sfbasis_z = evec_soc @ evec_ze_z



    #For X:
    dip_evec_ze_x = np.einsum('ai,kib,bj->kaj',np.conj(evec_ze_x).T , dip_evec_soc , evec_ze_x)
    m_LCP_ze_x = dip_evec_ze_x[1] - 1j * dip_evec_ze_x[2]
    m_RCP_ze_x = dip_evec_ze_x[1] + 1j * dip_evec_ze_x[2]


    #For Y:
    dip_evec_ze_y = np.einsum('ai,kib,bj->kaj',np.conj(evec_ze_y).T , dip_evec_soc , evec_ze_y)
    m_LCP_ze_y = dip_evec_ze_y[2] - 1j * dip_evec_ze_y[0]
    m_RCP_ze_y = dip_evec_ze_y[2] + 1j * dip_evec_ze_y[0]


    #For Z:
    dip_evec_ze_z = np.einsum('ai,kib,bj->kaj',np.conj(evec_ze_z).T , dip_evec_soc , evec_ze_z)
    m_LCP_ze_z = dip_evec_ze_z[0] - 1j * dip_evec_ze_z[1]
    m_RCP_ze_z = dip_evec_ze_z[0] + 1j * dip_evec_ze_z[1]


    #define Zero point
    en_soc = en_soc - en_soc[0]*np.ones(len(en_soc))
    #Build N
    N = np.zeros(n_micro_states)
    Z = partial_function(en_soc,T)
    for i in range(n_micro_states):
        N[i] = np.exp(-en_soc[i]/kb/T) / Z
    print("Boltzmann:")
    print(N)
    #exit()

    C = np.zeros(n_micro_states-1,dtype='complex')
    D = np.zeros(n_micro_states-1,dtype='complex')

    C_xyz = np.zeros((3,n_micro_states-1),dtype='complex')
    D_xyz = np.zeros((3,n_micro_states-1),dtype='complex')


    for I in range(n_micro_states-1):
        I += 1

        #####X
        LCP_square = np.conj(m_LCP_ze_x[0,I])  * m_LCP_ze_x[0,I]
        RCP_square = np.conj(m_RCP_ze_x[0,I])  * m_RCP_ze_x[0,I]
        C[I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)/3
        D[I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)/3

        C_xyz[0,I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)
        D_xyz[0,I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)

        #####Y
        LCP_square = np.conj(m_LCP_ze_y[0,I])  * m_LCP_ze_y[0,I]
        RCP_square = np.conj(m_RCP_ze_y[0,I])  * m_RCP_ze_y[0,I]
        C[I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)/3
        D[I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)/3

        C_xyz[1,I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)
        D_xyz[1,I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)

        #####Z
        LCP_square = np.conj(m_LCP_ze_z[0,I])  * m_LCP_ze_z[0,I]
        RCP_square = np.conj(m_RCP_ze_z[0,I])  * m_RCP_ze_z[0,I]
        C[I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)/3
        D[I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)/3

        C_xyz[2,I-1] += (N[0]-N[I]) * (LCP_square - RCP_square)
        D_xyz[2,I-1] += (N[0]-N[I]) * (LCP_square + RCP_square)

    C1 = np.zeros(n_micro_states-2)
    D1 = np.zeros(n_micro_states-2)
    #for I in range(n_micro_states-2):
    #    I += 2
    #    LCP_square = np.abs(m_LCP_ze[1,I]) ** 2
    #    RCP_square = np.abs(m_RCP_ze[1,I]) ** 2
    #
    #    C1[I-2] = (N[1]-N[I]) * (LCP_square - RCP_square)
    #    D1[I-2] = (N[1]-N[I]) * (LCP_square + RCP_square)


    return C, D, C_xyz, D_xyz, en_ze_total 






















def SUS(flag,interface,en_soc, evec_soc, rdm, S_total, I_total,HSOC, H_sf,origin_type = 'charge'):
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


    # Parameter
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17 #unit is Hartree/K
    J= (S*2.002319 + L ) #/2 #2 is Bohr magneton
    h_s = flag.step_h_s
    print("h_s=",h_s,"T")



    #ezMagnet set up 
    from NW2140 import magnetic_properties
    N_states = n_micro_states
    mux = -J[0]
    muy = -J[1]
    muz = -J[2]
    ZERO = H_sf[0,0]
    H_sf = (H_sf - ZERO *np.eye(n_micro_states)) * 219474.63136314
    HSOC = (HSOC) * 219474.63136314
    H_01 = H_sf + HSOC
    eval_H_01, evac_H_01 = np.linalg.eigh(H_01)
    SO_perturbed_matrix = np.diagflat(eval_H_01)


    #Powder data information
    
    if flag.powder == "gridpoints":
        print("Import gridpoints.txt")
        powder_data = np.genfromtxt("gridpoints.txt")
        data = powder_data
        phi, theta, weight = np.hsplit(data, 3) 

        Powder_data_xyzw = np.zeros([150,4])
        for i in range(150):
            H_dir_x = np.sin(theta[i])*np.cos(phi[i])
            H_dir_y = np.sin(theta[i])*np.sin(phi[i])
            H_dir_z = np.cos(theta[i])
            Powder_data_xyzw[i,0] = H_dir_x
            Powder_data_xyzw[i,1] = H_dir_y
            Powder_data_xyzw[i,2] = H_dir_z 
            Powder_data_xyzw[i,3] = weight[i]
    
    elif flag.powder == "REPULSION":
        print("Import REPULSION DATA")
        #from my own REPULSION
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "150_points.csv")
        print("Loading:", file_path)
        Powder_data_xyzw = np.loadtxt(file_path,delimiter=",",skiprows=0)

    elif flag.powder == "LebedevGrid":
        #from pyscf
        print("Import LebedevGrid in pyscf...")
        Powder_data_xyzw = pyscf.dft.LebedevGrid.MakeAngularGrid_266()
        print("Number of LebedevGrid point:",len(Powder_data_xyzw))


    ###Powder magnetization
    Bs_list = flag.Bs_powder_M
    T_list  = flag.T_powder_M
    Powder_magnetization(Powder_data_xyzw,Bs_list,T_list,en_soc,J,h_s)
    magnetic_properties.compute_average_magnetization(N_states, Bs_list, T_list, mux, muy, muz, SO_perturbed_matrix, type_of_func = "magnetization")


    ###Powder susceptibility
    Bs_list = flag.Bs_powder_chi
    T_list  = flag.T_powder_chi
    Powder_susceptibility(Powder_data_xyzw,Bs_list,T_list,en_soc,J,h_s)
    magnetic_properties.compute_average_susceptibility(N_states,  Bs_list, T_list, mux, muy, muz, SO_perturbed_matrix, type_of_func = "susceptibility")
    

    ###Vector magnetization
    B_vec = flag.B_vec_M
    Bs_list = flag.Bs_vec_M
    T_list  = flag.T_vec_M
    vector_magnetization(B_vec,Bs_list,T_list,en_soc,J,h_s)
    magnetic_properties.compute_magnetization_vector(N_states, Bs_list, B_vec,T_list, mux, muy, muz, SO_perturbed_matrix)


    ###Tensor  susceptibility
    B_vec = flag.B_vec_chi
    Bs_list = flag.Bs_vec_chi
    T_list  = flag.T_vec_chi
    tensor_susceptibility(B_vec,Bs_list,T_list,en_soc,J,h_s)
    magnetic_properties.compute_susceptibility_tensor(N_states,Bs_list, B_vec, T_list, mux, muy, muz, SO_perturbed_matrix) 

 

        

    ###############chi_av calcuated by M ################################## 
    #H = 1
    #chi_av = 0
    #M_av = 0
    #for i in range(150):
    #    H_dir_x = np.sin(theta[i])*np.cos(phi[i])
    #    H_dir_y = np.sin(theta[i])*np.sin(phi[i])
    #    H_dir_z = np.cos(theta[i])
    #    B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
    #    B_vec = np.reshape(B_vec,3)
    #    #M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]
    #
    #    h_s = 0.01
    #
    #    M1_cm3T = magnetization(H+h_s,B_vec,en_soc,J,T) *9.27401549e-21*6.0221367e23/10000#*0.5585  #convert Bohr mageton to cm3T 
    #    M2_cm3T = magnetization(H-h_s,B_vec,en_soc,J,T) *9.27401549e-21*6.0221367e23/10000#*0.5585 
    #    chi = (M1_cm3T-M2_cm3T) / (2*h_s)
    #    chi_av += chi * weight[i]
    ############################################################################ 
    

    ###############other way chi_av calcuated by M ################################## 
    #h_s = 0.01
    #H = 1
    #M_av_1 = 0
    #M_av_2 = 0
    #for i in range(150):
    #    H_dir_x = np.sin(theta[i])*np.cos(phi[i])
    #    H_dir_y = np.sin(theta[i])*np.sin(phi[i])
    #    H_dir_z = np.cos(theta[i])
    #    B_vec = np.array([H_dir_x, H_dir_y, H_dir_z])
    #    B_vec = np.reshape(B_vec,3)
    #    M_av_1 += magnetization(H+h_s,B_vec,en_soc,J,T) * weight[i]
    #    M_av_2 += magnetization(H-h_s,B_vec,en_soc,J,T) * weight[i]
    #
    #M_av_1_cm3T = M_av_1 *9.27401549e-21*6.0221367e23/10000
    #M_av_2_cm3T = M_av_2 *9.27401549e-21*6.0221367e23/10000
    #
    #chi_new = (M_av_1_cm3T-M_av_2_cm3T) / (2*h_s)
    #
    #print(H," ",chi_new*T)





def Powder_magnetization(powder_data,Bs_list,T_list,en_soc,J,h_s):
    
    M_av_all = np.zeros((len(T_list),len(Bs_list)))
    for I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            M_av = 0
            for i in range(len(powder_data)):
                B_vec = powder_data[i,0:3]
                B_vec = np.reshape(B_vec,3)
                weight = powder_data[i,3]
                #print(B_vec)
                M_av += magnetization(Bs,B_vec,en_soc,J,T,h_s) * weight
                
            M_av = float(M_av)
            #print(Bs,"  ",M_av)
            M_av_all[I,K] =  M_av

    print("\nPowder_magnetization(Bohr magneton)" )
    print("-----------------------------------")
    print("TEMP(K)   B(T)    M(Bohr magneton)")
    print("-----------------------------------")
    
    for  I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            print("%6.2f  %8.2f %14.6f " % (T, Bs, M_av_all[I,K]))


def Powder_susceptibility(powder_data,Bs_list,T_list,en_soc,J,h_s):
    
    chi_av_all= np.zeros((len(T_list),len(Bs_list)))
    for I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            chi_av = 0
            for i in range(len(powder_data)):
                B_vec1  = powder_data[i,0:3]
                B_vec1  = np.reshape(B_vec1,3)
                weight = powder_data[i,3]
                #M_av += magnetization(H,B_vec,en_soc,J,T) * weight[i]
                chi_av += susceptibility(Bs,B_vec1,en_soc,J,T,h_s,dB_k=B_vec1) * weight
            
            chi_av_all[I,K] = chi_av

    
    print("\nPowder_susceptibility(cm3/mol)" )
    print("--------------------------------------------")
    print("TEMP(K)   B(T)         X_av          X_av*T")
    print("--------------------------------------------")
    
    for  I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            print("%6.2f  %8.2f %14.6f %14.6f" % (T, Bs, chi_av_all[I,K],chi_av_all[I,K]*T))


def vector_magnetization(B_vec,Bs_list,T_list,en_soc,J,h_s):
    B_unit = np.eye(3)
    M_xyz_all= np.zeros((len(T_list),len(Bs_list),3))
    for I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            M_xyz_all[I,K,0] = magnetization(Bs,B_vec,en_soc,J,T,h_s,dB_k=B_unit[0])
            M_xyz_all[I,K,1] = magnetization(Bs,B_vec,en_soc,J,T,h_s,dB_k=B_unit[1])
            M_xyz_all[I,K,2] = magnetization(Bs,B_vec,en_soc,J,T,h_s,dB_k=B_unit[2])

    
    print("\nMagnetization vector (Bohr magneton) in B vector=",B_vec)
    print("--------------------------------------------------------")
    print("TEMP(K)   B(T)          Mx           My           Mz")
    print("--------------------------------------------------------")
    
    for  I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            print("%6.2f  %8.2f %14.6f %12.6f %12.6f" % (T, Bs, M_xyz_all[I,K,0],M_xyz_all[I,K,1],M_xyz_all[I,K,2]))


def tensor_susceptibility(B_vec,Bs_list,T_list,en_soc,J,h_s):
    print("Susceptibility tensor X*T (cm3/mol) in B vector=", B_vec)
    B_unit = np.eye(3)
    chi_eval_all= np.zeros((len(T_list),len(Bs_list),3))
    for I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            chi = np.zeros((3,3))
            for k in range(3):
                for l in range(3):
                    if k==l:
                        B_k=B_unit[k]
                        chi[k,k]= susceptibility(Bs,B_vec,en_soc,J,T,h_s,dB_k=B_k) 
                    else:
                        B_k=B_unit[k]
                        B_l=B_unit[l]
                        chi[k,l]= susceptibility(Bs,B_vec,en_soc,J,T,h_s,dB_k=B_k,dB_l=B_l) 

            chi_T = chi * T
            print("TEMP(K)=",T," Bs(T)=",Bs)
            print(chi_T)
            chi_T_eval, chi_T_evec = np.linalg.eigh(chi_T)
            chi_eval_all[I,K] = chi_T_eval

    print("\nEigenvalue of Susceptibility tensor * T (cm3K/mol)" )
    print("--------------------------------------------------------")
    print("TEMP(K)   B(T)         X1*T         X2*T         X3*T")
    print("--------------------------------------------------------")
    
    for  I in range(len(T_list)):
        T = T_list[I]
        for K in range(len(Bs_list)):
            Bs = Bs_list[K]
            print("%6.2f  %8.2f %14.6f %12.6f %12.6f" % (T, Bs, chi_eval_all[I,K,0],chi_eval_all[I,K,1],chi_eval_all[I,K,2]))

    






def magnetization(B_s,B_vec,en_soc,J,T,h_s,dB_k=None):
    
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17
    n_micro_states = len(en_soc)
    B_vec = B_vec / np.linalg.norm(B_vec)
    if dB_k is None:
        dB_k = B_vec
    else:
        dB_k = dB_k / np.linalg.norm(dB_k)
    
    #print("B_vec=",B_vec)
    #print("dB_k=",dB_k)

    #Set zero pint energy
    zero = en_soc[0]
    for i in range(n_micro_states):
        en_soc[i] = (en_soc[i] - zero)


    B_svec = B_s * B_vec
    en_ze =  E_ze(B_svec,en_soc,J)


    #B1 = [i * (B_s + h_s) for i in B_vec]
    #B2 = [i * (B_s - h_s) for i in B_vec]

    #B1 =[]
    #B2 =[]
    #for i in B_vec:
    #    B1.append(i * (B_s + h_s))
    #    B2.append(i * (B_s - h_s))
    B1 = B_svec + dB_k * h_s
    B2 = B_svec - dB_k * h_s
    #print("B1=",B1)
    #print("B2=",B2)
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
        MM -= dE[i] * np.exp(-(en_ze[i])/(T*kb))/Z *27.2113862459817/5.7883817982e-5

    return MM #in Bohr magneton unit
    

    
def susceptibility(B_s,B_vec1,en_soc,J,T,h_s,dB_k=None,dB_l=None):
    B_vec1 = B_vec1 / np.linalg.norm(B_vec1)
    dB_k = dB_k / np.linalg.norm(dB_k)
    kb = scipy.constants.k / 4.3597447222060e-18#* 2.294e+17
    n_micro_states = len(en_soc)
    B_svec1 = B_s * B_vec1
    en_ze =  E_ze(B_svec1,en_soc,J)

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

        Z1 = partial_function(E_ze1,T)
        Z2 = partial_function(E_ze2,T)
        Z3 = partial_function(E_ze3,T)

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

        Z1 = partial_function(E_ze1,T)
        Z2 = partial_function(E_ze2,T)
        Z3 = partial_function(E_ze3,T)
        Z4 = partial_function(E_ze4,T)
        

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

    return en_ze,evec_ze #Hartree

def partial_function(en_ze,T):
    kb = scipy.constants.k / 4.3597447222060e-18 #* 2.294e+17 #unit is Hartree/K
    
    Z=0
    ##print("en_ze=",en_ze)
    #print("final=")
    #print((en_ze[1]-en_ze[0] )/(T*kb)*4.3597482E-18)
    for i in range(len(en_ze)):
        Z += np.exp(-(en_ze[i])/(T*kb))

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


