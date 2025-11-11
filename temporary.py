import numpy as np
import pyscf.fci
import gc
from pyscf.fci.direct_spin1 import trans_rdm1s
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
    qdnevpt_evec  = method.evec_soc
    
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
        #print(Sy)
        s_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

        
    #print(s_mat[1])
    #print(s_mat[2])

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
    l_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            if J>=I:
                if  ((S_total[I]-S_total[J])<1e-8) and ((ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
                    rdm_mo = np.zeros((nmo, nmo),dtype='complex')  # Reset RDM in MO Basis   
                    #rdm_ca = method.interface.compute_rdm1(wfn[i], wfn[j], method.ref_nelecas[j])
                    rdm_aabb = trans_rdm1s(wfn[j],wfn[i],ncas,method.ref_nelecas[i])
                    rdm_ca = rdm_aabb[0] + rdm_aabb[1]

                    rdm_mo[ncore:ncore + ncas ,ncore:ncore + ncas] = rdm_ca
                    if I == J:
                        rdm_mo[:ncore, :ncore] = 2 * np.eye(method.ncore)
                
                    l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])
    l_mat[0] = l_mat[0] + np.conj(l_mat[0]).T
    l_mat[1] = l_mat[1] + np.conj(l_mat[1]).T
    l_mat[2] = l_mat[2] + np.conj(l_mat[2]).T
    #l_mat = -l_mat
    #print("lx=")
    #print(l_mat[0])
    #print("ly=")
    #print(l_mat[1])
    #print("Sz=")
    #print(l_mat[2])
    
    Kramer_index=0
    print("kramer_index(defined by user)=",Kramer_index)
    #Kramer_index = 0 #int(np.sum(qdnevpt_degeneracy[0:de_index]))
    #print("kramer_index(fix alaways set ground state)=",Kramer_index)
    Kramer_pair  = qdnevpt_evec[:,Kramer_index:Kramer_index+2] 
    
    # define unique Kramer's doublet
    test_kramer_z = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , s_mat[2] , Kramer_pair)
    if test_kramer_z[0,0] < 0:
        print("Change 0,1 -> 1,0")
        Kramer_pair[:, [0, 1]] = Kramer_pair[:, [1, 0]]

    test_kramer_x = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , s_mat[0] , Kramer_pair)
    if np.real(test_kramer_x[0,1]) < 0:
        print("Change 0 -> -0")
        Kramer_pair[:, 0] = - Kramer_pair[:, 0]

    print("Kramer_pair=")
    print(Kramer_pair)

    # S in Kramer_pair basis
    S_kramer = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair).T , s_mat , Kramer_pair)
    # L in Kramer_pair basis
    L_kramer = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair).T , l_mat , Kramer_pair) 

    #G_tensor = np.zeros((3,3),dtype='complex')
    #for k in range(3):
    #    for l in range(3):
    #        for u in range(2):
    #            for v in range(2):
    #                G_tensor[k,l] += 2 * (L_kramer[k,u,v] + 2.002319 * S_kramer[k,u,v] ) * (L_kramer[l,v,u] + 2.002319 * S_kramer[l,v,u] )


      
    print("##############################################################")
    
    print("Sx_Kramer=")
    print(S_kramer[0])
    print("Sy_Kramer=")
    print(S_kramer[1])
    print("Sz_Kramer=")
    print(S_kramer[2])

    print("Lx_Kramer=")
    print(L_kramer[0])
    print("Ly_Kramer=")
    print(L_kramer[1])
    print("Lz_Kramer=")
    print(L_kramer[2])
    
    print("Re S_11 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.real(S_kramer[0,0,0]),np.real(S_kramer[1,0,0]),np.real(S_kramer[2,0,0])))
    print("Re S_12 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.real(S_kramer[0,0,1]),np.real(S_kramer[1,0,1]),np.real(S_kramer[2,0,1])))
    print("Im S_12 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.imag(S_kramer[0,0,1]),np.imag(S_kramer[1,0,1]),np.imag(S_kramer[2,0,1])))

    print("Re L_11 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.real(L_kramer[0,0,0]),np.real(L_kramer[1,0,0]),np.real(L_kramer[2,0,0])))
    print("Re L_12 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.real(L_kramer[0,0,1]),np.real(L_kramer[1,0,1]),np.real(L_kramer[2,0,1])))
    print("Im L_12 (x,y,z) = %14.6f, %14.6f, %14.6f"%(np.imag(L_kramer[0,0,1]),np.imag(L_kramer[1,0,1]),np.imag(L_kramer[2,0,1])))
    
    # S matrix (Σ)
    Sigma=np.zeros((3,3))
    for k in range(3):
        Sigma[k,0] = 2 * np.real( S_kramer[k,1,0])                  
        Sigma[k,1] = 2 * np.imag( S_kramer[k,1,0])                           
        Sigma[k,2] = 2 * np.real( S_kramer[k,0,0])                       
        
    # L matrix (Λ)
    Lambda=np.zeros((3,3))
    for k in range(3):
        Lambda[k,0] = 2 * np.real( L_kramer[k,1,0])         
        Lambda[k,1] = 2 * np.imag( L_kramer[k,1,0])    
        Lambda[k,2] = 2 * np.real( L_kramer[k,0,0])        

    print("###################################################################################")
    print("Σ=")
    print(Sigma)
    G_sigma = np.einsum('km,lm->kl',2.002319 * Sigma,2.002319 * Sigma)
    G_sigma_en, G_sigma_evec = np.linalg.eigh(G_sigma)    
    G_sigma_en = np.sqrt(G_sigma_en)

    print("g_s=")
    print("%14.6f, %14.6f, %14.6f"%(G_sigma_en[0],G_sigma_en[1],G_sigma_en[2]))
    print("%14.6f, %14.6f, %14.6f"%(G_sigma_en[0]-2.002319,G_sigma_en[1]-2.002319,G_sigma_en[2]-2.002319))
    
    print("Λ=")
    print(Lambda)    
    G_Lambda = np.einsum('km,lm->kl', Lambda,  Lambda)
    G_Lambda_en, G_Lambda_evec = np.linalg.eigh(G_Lambda)
    G_Lambda_en = np.sqrt(G_Lambda_en)
    print("g_l=")
    print("%14.6f, %14.6f, %14.6f"%(G_Lambda_en[0],G_Lambda_en[1],G_Lambda_en[2]))
    
    print("##############################")
    g = 2.002319 * Sigma + Lambda
    G = np.einsum('km,lm->kl',g,g)

    print("g=")
    print(g)
    print("G=")
    print(G)
    #print("G_gtensor=")
    #print(G_tensor)

    G_en, G_evec = np.linalg.eigh(G)
    #G_tensor_en, G_tensor_evec = np.linalg.eigh(G_tensor)
    G_sq_en = np.sqrt(G_en)
    #G_tensor_sq_en = np.sqrt(G_tensor_en)
    print("%14.6f, %14.6f, %14.6f"%(G_sq_en[0],G_sq_en[1],G_sq_en[2]))
    print("%14.6f, %14.6f, %14.6f"%(G_sq_en[0]-2.002319,G_sq_en[1]-2.002319,G_sq_en[2]-2.002319),"g_e=2.002319")
    print("%14.3f, %14.3f, %14.3f, ptt(Kramer)"%(1000*(G_sq_en[0]-2.002319),1000*(G_sq_en[1]-2.002319),1000*(G_sq_en[2]-2.002319)))
    return G_sq_en
    
        
def gtensor_general(method, S_total, ms_total, I_total):
    print("Calculating g-tensor(general)...")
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
    qdnevpt_evec  = method.evec_soc
    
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
        print(Sy)
        s_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

        
    print(s_mat[1])
    print(s_mat[2])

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
    l_mat = np.zeros((3,n_micro_states,n_micro_states),dtype='complex')
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            if J>=I:
                if  ((S_total[I]-S_total[J])<1e-8) and ((ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
                    rdm_mo = np.zeros((nmo, nmo),dtype='complex')  # Reset RDM in MO Basis   
                    #rdm_ca = method.interface.compute_rdm1(wfn[i], wfn[j], method.ref_nelecas[j])
                    rdm_aabb = trans_rdm1s(wfn[j],wfn[i],ncas,method.ref_nelecas[i])
                    rdm_ca = rdm_aabb[0] + rdm_aabb[1]

                    rdm_mo[ncore:ncore + ncas ,ncore:ncore + ncas] = rdm_ca
                    if I == J:
                        rdm_mo[:ncore, :ncore] = 2 * np.eye(method.ncore)
                
                    l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])
    l_mat[0] = l_mat[0] + np.conj(l_mat[0]).T
    l_mat[1] = l_mat[1] + np.conj(l_mat[1]).T
    l_mat[2] = l_mat[2] + np.conj(l_mat[2]).T

    Kramer_index = 0 #int(np.sum(qdnevpt_degeneracy[0:de_index]))
    print("kramer_index(fix alaways set ground state)=",Kramer_index)
    S = (-1 + np.sqrt(1+4*S_total[0])) / 2
    multicity = np.round(S*2+1)
    multicity = int(multicity)
    print("Calculating g-tensor for multicity = ", multicity )
    Kramer_pair  = qdnevpt_evec[:,Kramer_index:Kramer_index+multicity] 
    
    # define unique Kramer's doublet
    test_kramer_z = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , s_mat[2] , Kramer_pair)
    print("kramer_z_old=")
    print(test_kramer_z)

    test_kramer_lx = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , l_mat[0] , Kramer_pair)
    print("kramer_lx_old=")
    print(test_kramer_lx)

    test_kramer_ly = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , l_mat[1] , Kramer_pair)
    print("kramer_ly_old=")
    print(test_kramer_ly)
    
    test_kramer_lz = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair).T , l_mat[2] , Kramer_pair)
    print("kramer_lz_old=")
    print(test_kramer_lz)

    test_Jz = test_kramer_lz + test_kramer_z * 2.002319

    #z_en, z_evec = np.linalg.eigh(test_kramer_z)#test_Jz)
    #print("Use Sz to transform...")
    
    z_en, z_evec = np.linalg.eigh(test_Jz)
    print("Use Jz to transform...")

    Kramer_pair_2 = Kramer_pair @ z_evec
    

    #test_kramer_z = np.diag(test_kramer_z)
    test_kramer_z = np.real(z_en)
    print("kramer_z=", test_kramer_z)
    reorder_list  = np.argsort(test_kramer_z)

    #print("reorder=", reorder_list)
    #Kramer_pair_new = np.zeros([ncasci,3],dtype='complex')
    #Kramer_pair_new[:,0] = Kramer_pair_2[:,reorder_list[2]]
    #Kramer_pair_new[:,1] = Kramer_pair_2[:,reorder_list[1]]
    #Kramer_pair_new[:,2] = Kramer_pair_2[:,reorder_list[0]]

    Kramer_pair_new = Kramer_pair
    test_kramer_z = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair_new).T , s_mat[2] , Kramer_pair_new)

    print("after=", test_kramer_z )

    test_kramer_x = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair_new).T , s_mat[0] , Kramer_pair_new)
    
    print("Sx=")
    print(test_kramer_x)
    #if np.real(test_kramer_y[0,1]) < 0:
    #    #print("Change 0 -> -0")
    #    Kramer_pair[:, 0] = - Kramer_pair[:, 0]

    #print(qdnevpt_evec)
    print("Kramer_pair_new=")
    print(Kramer_pair_new)
    
   
    
    # S in Kramer_pair basis
    S_kramer = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair_new).T , s_mat , Kramer_pair_new)
    # L in Kramer_pair basis
    L_kramer = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair_new).T , l_mat , Kramer_pair_new) 
    
    
    Hab = L_kramer + S_kramer * 2.002319
    print("Hab=")
    print(Hab)
    
    g=np.zeros([3,3])
    for i in range(3):
      g[i,0] = np.real(Hab[i,0,1]) *2/np.sqrt(S*2)
      g[i,1] = np.imag(Hab[i,0,1]) *(-2)/np.sqrt(S*2)
      g[i,2] = np.real(Hab[i,0,0])/S
    
    #g[1,1] = - g[1,1]
    #print(g)
    #g = (g + g.T)/2
    G = np.einsum('km,lm->kl',g,g)

    print("g=")
    print(g)
    print("G=")
    print(G)
    #print("G_gtensor=")
    #print(G_tensor)

    G_en, G_evec = np.linalg.eigh(G)
    #G_tensor_en, G_tensor_evec = np.linalg.eigh(G_tensor)
    G_sq_en = np.sqrt(G_en)
    #G_tensor_sq_en = np.sqrt(G_tensor_en)
    print("%14.6f, %14.6f, %14.6f"%(G_sq_en[0],G_sq_en[1],G_sq_en[2]))
    print("%14.6f, %14.6f, %14.6f"%(G_sq_en[0]-2.002319,G_sq_en[1]-2.002319,G_sq_en[2]-2.002319))
    print("%14.3f, %14.3f, %14.3f, ptt(general)"%(1000*(G_sq_en[0]-2.002319),1000*(G_sq_en[1]-2.002319),1000*(G_sq_en[2]-2.002319)))





