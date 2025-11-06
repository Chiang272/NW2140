import numpy as np
import pyscf.fci
import gc
#from scipy.linalg import block_diag
#import prism_beta.dkh as somf


def gtensor(method, S_total, ms_total, I_total):
    print("Calculating g-tensor...")
    mf = method.interface.mf
    mo = method.mo
    ncore = method.ncore 
    #n_micro_states = sum(method.ref_wfn_deg)
    n_states = sum(method.ref_wfn_deg)
    n_micro_states = len(S_total)
    dip_mom_ao = method.interface.dip_mom_ao
    mo_coeff = method.mo
    nmo = method.nmo
    ncas = method.ncas
    
    S = np.zeros(n_states)
    for i in range(n_micro_states):
        I = I_total[i]
        S[I] = S_total[i]
    print(S_total)
    print(S)

    multiplicity=[]
    for I in range(n_states):
        multiplicity.append(int(S[I]*2 + 1))

    wfn = np.einsum('ij,iab->jab',method.evec,method.ref_wfn)
    wfn = list(wfn)

    #contruct S matrix
    S_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
    S_mat[2] = np.diag(ms_total)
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
        S_mat[0,A:A+multiplicity[I],A:A+multiplicity[I]]=Sx
        
        #Sy
        Sy = -C/2 * 1j
        Sy = np.diag(Sy,1)
        Sy = Sy - Sy.T
        print(Sy)
        S_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

        
    print(S_mat[1])
    print(S_mat[2])

    ###L part########
    origin_type = 'charge'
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
    #print("set_different_origin")
    l1_ao += -1j * mf.mol.intor('cint1e_cg_irxp_sph', comp=3)#, hermi=1) #cint1e_cg_irxp_sph int1e_giao_irjxp_sph
    
    # AO -> MO basis:
    l1_mo = np.einsum('xpq,pi,qj->xij',l1_ao,mo,mo) 
    

        
        


