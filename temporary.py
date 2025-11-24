import numpy as np
import pyscf.fci
import gc
from pyscf.fci.direct_spin1 import trans_rdm1s
#from scipy.linalg import block_diag
#import prism_beta.dkh as somf


def RDM_so(method):
    print("\n \n \n Prisim_beta")
    print("Consider spin-orbit coupling effect...")
    ref_wfn =method.ref_wfn  
    ncas = method.ncas 
    ref_nelecas = method.ref_nelecas 
    ref_wfn_spin_mult = method.ref_wfn_spin_mult
    S =  [round((spin_mult-1)/2,2) for spin_mult in ref_wfn_spin_mult]     
    nstate = len(ref_wfn)


    ##test by using CASSCF######
    #print("This is SOC-CASSCF")
    #method.evec_qdnevpt2 = np.diag(np.ones(len(ref_wfn)))
    #method.en_qdnevpt2 = method.e_ref_cas 
    ##test by using CASSCF######

    evec = method.evec
    en = method.en

    #Get target state psi (wfn)
    wfn = np.einsum('ij,iab->jab',evec,ref_wfn)
    
    #Get ms 
    ms = []
    for I in range(nstate):
        sz = method.interface.apply_S_z(wfn[I],ncas,ref_nelecas[I])
        ms.append(np.dot(wfn[I].ravel(), sz.ravel()))

    ms = [round(elem,2) for elem in ms]

    # Generate all ms states:
    print("Generate all ms states...")
    e_cas_roots_spinstate = []
    wfn_spinstate = []
    ms_spinstate = []
    nele_spinstate = []
    E_spinstate = []

    for root in range(nstate):
        n_plus = int(S[root] - ms[root])
        n_minus =  int(ms[root] + S[root])
        wfn_S = []
        ms_S = []
        nele_S = []
        E_S = []

        wfn_S.append(wfn[root])
        ms_S.append(ms[root])
        nele_S.append(ref_nelecas[root])
        E_S.append(en[root])

        spin_wf_plus = wfn[root]
        spin_wf_minus = wfn[root]
        spin_nelec_plus = ref_nelecas[root]
        spin_nelec_minus = ref_nelecas[root]

        #Operate plus
        for I in range(n_plus):
            # Apply spin operators for finding ms values
            sz_plus = method.interface.apply_S_z(spin_wf_plus, ncas, spin_nelec_plus)
            msz_plus = np.dot(spin_wf_plus.ravel(), sz_plus.ravel())
            # Apply Raising operator:
            spin_wf_plus, spin_nelec_plus = method.interface.apply_S_plus(spin_wf_plus, ncas, spin_nelec_plus)
            # Normalize the wfn
            spin_wf_plus = spin_wf_plus/(np.sqrt(S[root]*(S[root]+1) - msz_plus*(msz_plus + 1)))
            # Add spin states to list
            wfn_S.append(spin_wf_plus)
            ms_S.append(msz_plus+1)
            E_S.append(en[root])
            nele_S.append(spin_nelec_plus)

        #Operate minus
        for I in range(n_minus):
            # Apply spin operators for finding ms values
            sz_minus = method.interface.apply_S_z(spin_wf_minus, ncas, spin_nelec_minus)
            msz_minus = np.dot(spin_wf_minus.ravel(), sz_minus.ravel()) 
            # Apply lowering operator:
            spin_wf_minus, spin_nelec_minus = method.interface.apply_S_minus(spin_wf_minus, ncas, spin_nelec_minus)
            # Normalize the wfn
            spin_wf_minus = spin_wf_minus/(np.sqrt(S[root]*(S[root]+1) - msz_minus*(msz_minus - 1)))
            # Add spin states to list
            wfn_S.append(spin_wf_minus)
            ms_S.append(msz_minus-1)
            E_S.append(en[root])
            nele_S.append(spin_nelec_minus)

        ms_S, nele_S,wfn_S,E_S = zip(*sorted(zip(ms_S, nele_S,wfn_S,E_S), reverse=True))
        ms_S= [round(elem,2) for elem in ms_S]
        
        #saving...
        for i in range(len(wfn_S)):
            ms_spinstate.append(ms_S[i])
            nele_spinstate.append(nele_S[i])
            wfn_spinstate.append(wfn_S[i])
            E_spinstate.append(E_S[i])

    nstate_spinstate = len(ms_spinstate)
    ncas_so = ncas *2
    print(ms_spinstate)
    #calculate rdm_so_ca:
    print("calculate rdm...")
    rdm_so_ca = np.zeros((nstate_spinstate, ncas_so, ncas_so))    
    for ind, wfn in enumerate(wfn_spinstate):
        rdm_so_ca[ind] = compute_rdm_ca_so(method.interface, wfn_spinstate[ind], wfn_spinstate[ind], nele_spinstate[ind], nele_spinstate[ind])
    
    # Compute transition RDMs
    print("calculate trdm...")
    rdm_so_tca = compute_rdm_tcat_so(method.interface, wfn_spinstate, nele_spinstate, offset = -1)

    method.ncasci = nstate_spinstate
    method.rdm_so.ca = rdm_so_ca
    method.rdm_so.tca = rdm_so_tca
 
#from rdms.py in prisim_beta
def compute_rdm_ca_so(interface, bra = None, ket = None, nelecas_bra = None, nelecas_ket = None):

    ncas = interface.ncas

    #if bra is None:
    #    bra = interface.wfn_casscf
    #if ket is None:
    #    ket = interface.wfn_casscf
    #if nelecas_bra is None:
    #    nelecas_bra = interface.nelecas
    #if nelecas_ket is None:
    #    nelecas_ket = interface.nelecas

    rdm = interface.compute_rdm_ca_si(bra, ket, nelecas_bra, nelecas_ket)

    rdm_so = np.zeros((2 * ncas, 2 * ncas))
    if rdm[0] is not None:
        rdm_so[::2,::2] = rdm[0].copy()
    if rdm[1] is not None:
        rdm_so[::2,1::2] = rdm[1].copy()
    if rdm[2] is not None:
        rdm_so[1::2,::2] = rdm[2].copy()
    if rdm[3] is not None:
        rdm_so[1::2,1::2] = rdm[3].copy()

    return rdm_so

#from rdms.py in prisim_beta
def compute_rdm_tcat_so(interface, wfns, nelecasci, offset = 0):

    if (not isinstance(wfns, list) or not isinstance(nelecasci, list)):
        raise Exception("Provided wavefunctions and electron counts need to be stored as lists!")

    if len(wfns) != len(nelecasci):
        raise Exception("Number of wavefunctions and electron counts does not match!")

    ncas = interface.ncas

    nroots = len(wfns)

    dim = (nroots + offset) * (nroots + 1 + offset) // 2

    rdm_so = np.zeros((dim, 2 * ncas, 2 * ncas))
    
    # Loop over unique combination of states
    for I in range(nroots):
        for J in range(I + 1 + offset):
            P = (I + offset) * (I + 1 + offset) // 2 + J
            rdm_so[P] = compute_rdm_ca_so(interface, wfns[I], wfns[J], nelecasci[I], nelecasci[J])
    
    return rdm_so


def l_rdm_mat(method,l1_mo, S_total, ms_total, I_total):
    
    RDM_so(method)
    mf = method.interface.mf
    mo = method.mo
    ncore = method.ncore 
    #n_micro_states = sum(method.ref_wfn_deg)
    nmo = method.nmo
    ncas = method.ncas
    ncore_so = method.ncore *2
    rdm_ca_so = method.rdm_so.ca
    trdm_ca_so = method.rdm_so.tca
    ncas_so = ncas *2

    rdm_total = np.zeros((nmo*2, nmo*2))
    rdm_total[:ncore_so, :ncore_so] += np.identity(ncore_so)
    ncasci=len(method.evec_soc)
    ms = ms_total
    spin_sq = S_total
    l_mat = np.zeros((3,ncasci,ncasci),dtype='complex')

    for I in range(ncasci):
        for J in range(ncasci):
            if I==J:

                # Spin-part
                #T_x = 0.5 * (rdm_ca_so[I, 1::2, ::2] + rdm_ca_so[J, ::2, 1::2])
                #T_y = 0.5j * (rdm_ca_so[I, 1::2, ::2] - rdm_ca_so[J, ::2, 1::2])
                #T_z = 0.5 * (rdm_ca_so[I, ::2, ::2] - rdm_ca_so[J, 1::2, 1::2])
                #s_mat[0,I,J] += np.trace(T_x)
                #s_mat[1,I,J] += np.trace(T_y)
                #s_mat[2,I,J] += np.trace(T_z)
                
                # L-part
                rdm_total[ncore_so:ncore_so + ncas_so, ncore_so:ncore_so+ncas_so] = rdm_ca_so[I]
                T0_0 =  (rdm_total[::2,::2] + rdm_total[1::2,1::2])

                l_mat[0,I,J] += np.einsum('ij,ij',T0_0,l1_mo[0])
                l_mat[1,I,J] += np.einsum('ij,ij',T0_0,l1_mo[1])
                l_mat[2,I,J] += np.einsum('ij,ij',T0_0,l1_mo[2])
            
            elif I>J:
                P = (I*(I-1))//2 + J

                # Spin-part
                #T_x = 0.5 * (trdm_ca_so[P, 1::2,::2] + trdm_ca_so[P,::2,1::2])
                #T_y = 0.5j * (trdm_ca_so[P, 1::2, ::2] - trdm_ca_so[P, ::2, 1::2])
                #T_z = 0.5 * (trdm_ca_so[P, ::2, ::2] - trdm_ca_so[P, 1::2, 1::2])
                #
                #s_mat[0,I,J] += np.trace(T_x)
                #s_mat[1,I,J] += np.trace(T_y)
                #s_mat[2,I,J] += np.trace(T_z)
                
                # L-part
                if (ms[I] == ms[J]) and (spin_sq[I] == spin_sq[J]): 
                    rdm_total[ncore_so:ncore_so+ncas_so, ncore_so:ncore_so+ncas_so] = trdm_ca_so[P]
                    T0_0 =  (rdm_total[::2,::2] + rdm_total[1::2,1::2])

                    l_mat[0,I,J] += np.einsum('ij,ij',T0_0,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',T0_0,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',T0_0,l1_mo[2])

            elif J>I:
                P = (J*(J-1))//2 + I
                trdm_ca_so_t = trdm_ca_so[P].T

                # Spin-part
                #T_x = 0.5 * (trdm_ca_so_t[1::2,::2] + trdm_ca_so_t[::2,1::2])
                #T_y = 0.5j * (trdm_ca_so_t[1::2, ::2] - trdm_ca_so_t[::2, 1::2])
                #T_z = 0.5 * (trdm_ca_so_t[::2, ::2] - trdm_ca_so_t[1::2, 1::2])

                #s_mat[0,I,J] += np.trace(T_x)
                #s_mat[1,I,J] += np.trace(T_y)
                #s_mat[2,I,J] += np.trace(T_z)
                
                # L-part
                if (ms[I] == ms[J]) and (spin_sq[I] == spin_sq[J]): 
                    rdm_total[ncore_so:ncore_so+ncas_so, ncore_so:ncore_so+ncas_so] = trdm_ca_so_t
                    T0_0 =  (rdm_total[::2,::2] + rdm_total[1::2,1::2])
                    
                    l_mat[0,I,J] += np.einsum('ij,ij',T0_0,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',T0_0,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',T0_0,l1_mo[2])
    
    return l_mat


def gtensor(method, evec_soc, S_total, ms_total, I_total):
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
    qdnevpt_evec  = evec_soc
    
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
                if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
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
        s_mat[1,A:A+multiplicity[I],A:A+multiplicity[I]]=Sy

        A += multiplicity[I]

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
                if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
                    rdm_mo = np.zeros((nmo, nmo),dtype='complex')  # Reset RDM in MO Basis   
                    #rdm_ca = method.interface.compute_rdm1(wfn[i], wfn[j], method.ref_nelecas[j])
                    rdm_aabb = trans_rdm1s(wfn[j],wfn[i],ncas,method.ref_nelecas[i])
                    rdm_ca = rdm_aabb[0] + rdm_aabb[1]

                    rdm_mo[ncore:ncore + ncas ,ncore:ncore + ncas] = rdm_ca
                    if I == J:
                        rdm_mo[:ncore, :ncore] = 2 * np.eye(method.ncore)
                    #print(rdm_mo)
                    #exit()
                    l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])
    l_mat[0] = l_mat[0] + np.conj(l_mat[0]).T
    l_mat[1] = l_mat[1] + np.conj(l_mat[1]).T
    l_mat[2] = l_mat[2] + np.conj(l_mat[2]).T


    #l_mat_rdm = l_rdm_mat(method,l1_mo, S_total, ms_total, I_total)

    #print(l_mat_rdm[0]-l_mat[0])   
    #print(l_mat_rdm[1]-l_mat[1])
    #print(l_mat_rdm[2]-l_mat[2])     
    #print(l_mat_rdm[2])
    #print(l_mat[2])            
    
    #exit()
  

    Kramer_index = 0 #int(np.sum(qdnevpt_degeneracy[0:de_index]))
    print("kramer_index(alaways set ground state)=",Kramer_index)
    S = S_total[0]
    multicity = np.round(S*2+1)
    multicity = int(multicity)
    print("Calculating g-tensor for multicity = ", multicity )
    Kramer_pair  = qdnevpt_evec[:,Kramer_index:Kramer_index+multicity] 
    
    # define unique Kramer's doublet
    S_old = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair).T , s_mat , Kramer_pair)
    L_old = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair).T , l_mat , Kramer_pair)

    test_Jz = L_old + S_old * 2.002319
    Hab_old = L_old + S_old * 2.002319

    #z_en, z_evec = np.linalg.eigh(test_kramer_z)#test_Jz)
    #print("Use Sz to transform...")
    
    z_en, z_evec = np.linalg.eigh(Hab_old[2])
    print("Use Jz to transform...")
    Kramer_pair_2 = Kramer_pair @ z_evec
    Kramer_pair_new =  Kramer_pair_2

    #test_kramer_z = np.real(z_en)
    #print("kramer_z=", test_kramer_z)
    #reorder_list  = np.argsort(test_kramer_z)

    #print("reorder=", reorder_list)
    #Kramer_pair_new = np.zeros([ncasci,3],dtype='complex')
    #Kramer_pair_new[:,0] = Kramer_pair_2[:,reorder_list[2]]
    #Kramer_pair_new[:,1] = Kramer_pair_2[:,reorder_list[1]]
    #Kramer_pair_new[:,2] = Kramer_pair_2[:,reorder_list[0]]

   #Kramer_pair_new = Kramer_pair
    #test_kramer_z = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair_new).T , s_mat[2] , Kramer_pair_new)

    #print("after=", test_kramer_z )

    #test_kramer_x = np.einsum('ai,ib,bj->aj',np.conj(Kramer_pair_new).T , s_mat[0] , Kramer_pair_new)
    
    #print("Sx=")
    #print(test_kramer_x)
    #if np.real(test_kramer_y[0,1]) < 0:
    #    #print("Change 0 -> -0")
    #    Kramer_pair[:, 0] = - Kramer_pair[:, 0]

    #print(qdnevpt_evec)
    #print("Kramer_pair_new=")
    #print(Kramer_pair_new)
    
   
    
    # S in Kramer_pair basis
    S_new = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair_new).T , s_mat , Kramer_pair_new)
    # L in Kramer_pair basis
    L_new = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair_new).T , l_mat , Kramer_pair_new) 
    
    
    Hab_new = L_new + S_new * 2.002319
    Hab = Hab_new
    #print(l_mat[0])
    print(S_old[0])
    print(L_old[0])
    print("Hab=")
    print(Hab)
    #print("S???")
    #print(S)
    g=np.zeros([3,3])
    for i in range(3):
      g[i,0] = np.real(Hab[i,0,1]) *2/np.sqrt(S*2)
      g[i,1] = np.imag(Hab[i,0,1]) *(-2)/np.sqrt(S*2)
      g[i,2] = np.real(Hab[i,0,0])/S
    
    #g[0,2]=0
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





