
def Initialize_SOC(method):
    print("\n \n \n Prisim_beta")
    print("Consider spin-orbit coupling effect...")
    ref_wfn =method.ref_wfn  
    ncas = method.ncas 
    ref_nelecas = method.ref_nelecas 
    ref_wfn_spin_mult = method.ref_wfn_spin_mult
    S =  [round((spin_mult-1)/2,2) for spin_mult in ref_wfn_spin_mult]     
    nstate = len(ref_wfn)

    if method.evec_qdnevpt2 is None:
        print("It is NEVPT2")
        method.evec_qdnevpt2 = np.diag(np.ones(len(ref_wfn)))
    else:
        print("It is QDNEVPT2")

    ##test by using CASSCF######
    #print("This is SOC-CASSCF")
    #method.evec_qdnevpt2 = np.diag(np.ones(len(ref_wfn)))
    #method.en_qdnevpt2 = method.e_ref_cas 
    ##test by using CASSCF######

    evec = method.evec_qdnevpt2
    en = method.en_qdnevpt2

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
       
    print("construct HSOC matrix...")
    #method.h_soc = bpsomf(method)
    print("Use general_somf...")
    from prism import general_somf
    method.h_soc = general_somf.getSOC_integrals(method)
    
    #exit()
    HSOC = compute_h_somf1(method)
    H_sf = np.diag(E_spinstate).astype('complex')
    
    en_soc, evec_soc = np.linalg.eigh(HSOC+H_sf)

    print("\n Absolute energies in a.u |||| Excitation energies in a.u ||  eV ||  cm-1\n*****************************")
    for e in en_soc:
        print("%14.6f ||||  %14.6f  ||  %14.6f  ||   %8.2f"%((e), (e-en_soc[0]),((e-en_soc[0])*27.2114),((e-en_soc[0])*219474.63)))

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


#from qd_nevpt_h_eff in prisim_beta 
def compute_h_somf1(qd_nevpt):

    # Print the parameters for SOC:
    print("Building BP-SOC Hamiltonian: Two-electron approximation: SOMF.......\n")
    #Define dimensions
    ncasci = qd_nevpt.ncasci
    ncas = qd_nevpt.ncas
    ncore = qd_nevpt.ncore
    #dim = len(qd_nevpt.wfn_casscf)

    #Import trdms and rdms for SOC in QDNEVPT2.
    rdm_ca_so = qd_nevpt.rdm_so.ca
    trdm_soc_ca = qd_nevpt.rdm_so.tca
    #Import the X2c/BP somf integrals:
    h_soc = np.zeros((3,ncas,ncas),dtype='complex')
    for comp in range(3):
        h_soc[comp] = qd_nevpt.h_soc[comp,ncore:ncore+ncas,ncore:ncore+ncas]

    # Evaluation of Matrix elements in hamiltonian:
    h1_plus = -(h_soc[0] + (1j*h_soc[1]))/np.sqrt(2)
    h1_minus = (h_soc[0] - (1j*h_soc[1]))/np.sqrt(2)
    h1_zero = h_soc[2]

    # Construct Matrix elements for one-electron part.
    H_SOC = np.zeros((ncasci, ncasci), dtype = complex)
    for I in range(ncasci):
        T_plus = -(rdm_ca_so[I, ::2, 1::2].copy())/np.sqrt(2)
        T_minus = (rdm_ca_so[I, 1::2, ::2].copy())/np.sqrt(2)
        T_0 = 0.5*(rdm_ca_so[I,::2,::2]-rdm_ca_so[I,1::2,1::2])
            
        H_SOC[I,I] += np.einsum('pq,pq', h1_zero, T_0)
        H_SOC[I,I] -= np.einsum('pq,pq', h1_plus, T_minus)
        H_SOC[I,I] -= np.einsum('pq,pq', h1_minus, T_plus)

        for J in range(I):
                
            if (I>J):
                P = (((I-1)*I)//2) + J
                T_plus = -(trdm_soc_ca[P, ::2, 1::2].copy())/np.sqrt(2)
                T_minus = (trdm_soc_ca[P, 1::2, ::2].copy())/np.sqrt(2)
                T_0 = 0.5*(trdm_soc_ca[P,::2,::2]-trdm_soc_ca[P,1::2,1::2])
                    
                H_SOC[I,J] += np.einsum('pq,pq', h1_zero, T_0)
                H_SOC[I,J] -= np.einsum('pq,pq', h1_plus, T_minus)
                H_SOC[I,J] -= np.einsum('pq,pq', h1_minus, T_plus)

                H_SOC[J,I] = np.conj(H_SOC[I,J]).T

    return H_SOC


def bpsomf(method):
    '''BP SOMF and full integrals given by:
        BP h1 =  0.5 alpha^2  W_sd 
        BP h2 =  (2g_soo + g_sso) ; refer to Majumder 2023'''

    from scipy import constants

    print("Get the BP-SO integrals in MO basis: BP-SOMF")
    nmo = method.nmo
    ncas = method.ncas
    ncore = method.ncore
    nextern = method.nextern
    nocc = method.nocc
    mf = method.interface.mf
    ncasci = method.ncasci
    if ncas > 0:
        if method.method == 'mr-adc(0)' or method.method == 'mr-adc(1)' or method.method == 'mr-adc(2)' or method.method == 'mr-adc(2)-x':
            rdm_ca_so = method.rdm_so.tcat
        else:
            rdm_ca_so = method.rdm_so.ca
    
    mf = method.interface.mf
    mo = method.mo
    mo_e = mo[:, method.nocc:].copy()
    mo_c = mo[:, :ncore].copy()
    mo_a = mo[:, ncore:ncore+ncas].copy()

    # 1e-SOC integrals in AO.
    h1_soc_ao = 0

    for atm in range(mf.mol.natm):
        mf.mol.set_rinv_origin(mf.mol.atom_coord(atm))
        h1_soc_ao += (mf.mol.intor('int1e_prinvxp_sph')*mf.mol.atom_charge(atm))
    # 1e-SOC integrals in MO.
    h1_soc = np.einsum('xpq,pi,qj->xij',h1_soc_ao,mo,mo)
    h1_soc = 0.5j*(h1_soc.astype('complex')*((constants.alpha)**2))
    
    # 2e-SOC integrals in MO representation:
    v_soc_aaaa = transform_2e_integrals_soc(mf.mol, mo_a,mo_a,mo_a,mo_a)
    v_soc_acac = transform_2e_integrals_soc(mf.mol, mo_a,mo_a,mo_c,mo_c)
    v_soc_caac = transform_2e_integrals_soc(mf.mol, mo_c,mo_a,mo_a,mo_c)
    v_soc_caca = transform_2e_integrals_soc(mf.mol, mo_c,mo_c,mo_a,mo_a)
    v_soc_acca = transform_2e_integrals_soc(mf.mol, mo_a,mo_c,mo_c,mo_a)
    v_soc_cccc = transform_2e_integrals_soc(mf.mol, mo_c,mo_c,mo_c,mo_c)
    v_soc_ecec = transform_2e_integrals_soc(mf.mol, mo_e,mo_e,mo_c,mo_c)
    v_soc_ceec = transform_2e_integrals_soc(mf.mol, mo_c,mo_e,mo_e,mo_c)
    v_soc_eaea = transform_2e_integrals_soc(mf.mol, mo_e,mo_e,mo_a,mo_a)
    v_soc_aeea = transform_2e_integrals_soc(mf.mol, mo_a,mo_e,mo_e,mo_a)
    v_soc_ccac = transform_2e_integrals_soc(mf.mol, mo_c,mo_a,mo_c,mo_c)
    v_soc_cacc = transform_2e_integrals_soc(mf.mol, mo_c,mo_c,mo_a,mo_c)
    v_soc_caaa = transform_2e_integrals_soc(mf.mol, mo_c,mo_a,mo_a,mo_a)
    v_soc_acaa = transform_2e_integrals_soc(mf.mol, mo_a,mo_a,mo_c,mo_a)
    v_soc_aaca = transform_2e_integrals_soc(mf.mol, mo_a,mo_c,mo_a,mo_a)
    v_soc_caec = transform_2e_integrals_soc(mf.mol, mo_c,mo_e,mo_a,mo_c)
    v_soc_ceac = transform_2e_integrals_soc(mf.mol, mo_c,mo_a,mo_e,mo_c)
    v_soc_aaea = transform_2e_integrals_soc(mf.mol, mo_a,mo_e,mo_a,mo_a)
    v_soc_aeaa = transform_2e_integrals_soc(mf.mol, mo_a,mo_a,mo_e,mo_a)
    v_soc_ecac = transform_2e_integrals_soc(mf.mol, mo_e,mo_a,mo_c,mo_c)
    v_soc_eaaa = transform_2e_integrals_soc(mf.mol, mo_e,mo_a,mo_a,mo_a)
    v_soc_ccec = transform_2e_integrals_soc(mf.mol, mo_c,mo_e,mo_c,mo_c)
    v_soc_cecc = transform_2e_integrals_soc(mf.mol, mo_c,mo_c,mo_e,mo_c)
    v_soc_caea = transform_2e_integrals_soc(mf.mol, mo_c,mo_e,mo_a,mo_a)
    v_soc_acea = transform_2e_integrals_soc(mf.mol, mo_a,mo_e,mo_c,mo_a)
    v_soc_aeca = transform_2e_integrals_soc(mf.mol, mo_a,mo_c,mo_e,mo_a)

    ##### Build density matrix:
    dm_c = 2*(np.diag(np.ones(ncore)))
    dm_a = np.zeros((ncas,ncas))
    if ncas > 0:
        if method.method == 'qd-nevpt2':
            for I in range(ncasci):
                dm_a += (1/ncasci)*(rdm_ca_so[I,::2,::2] + rdm_ca_so[I,1::2,1::2])
        else:
            for I in range(ncasci):
                P = (I*(I+1))//2 + I
                dm_a += (1/ncasci)*(rdm_ca_so[P,::2,::2] + rdm_ca_so[P,1::2,1::2])
    
    ##### Build SOMF effective integrals:
    h2_somf = np.zeros((3, nmo,nmo), dtype = 'complex')
    if ncas > 0:
        # h2-somf- aa terms
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_acac)         
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_caac)     
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_caac)     
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_aaaa)      
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_aaaa)
        h2_somf[:,ncore:ncore+ncas,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_aaaa)  

    # h2-somf- cc terms
    h2_somf[:,:ncore,:ncore] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_cccc)         
    h2_somf[:,:ncore,:ncore] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_cccc)     
    h2_somf[:,:ncore,:ncore] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_cccc)     
    h2_somf[:,:ncore,:ncore] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_caca)      
    h2_somf[:,:ncore,:ncore] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_acca)
    h2_somf[:,:ncore,:ncore] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_acca)

    # h2-somf- ee terms
    h2_somf[:,nocc:,nocc:] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_ecec)         
    h2_somf[:,nocc:,nocc:] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_ceec)     
    h2_somf[:,nocc:,nocc:] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_ceec)     
    h2_somf[:,nocc:,nocc:] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_eaea)      
    h2_somf[:,nocc:,nocc:] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_aeea)
    h2_somf[:,nocc:,nocc:] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_aeea)

    if ncas > 0:
        #h2-somf- ca terms
        h2_somf[:,:ncore,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_ccac)         
        h2_somf[:,:ncore,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_ccac)     
        h2_somf[:,:ncore,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_cacc)     
        h2_somf[:,:ncore,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_caaa)      
        h2_somf[:,:ncore,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_acaa)
        h2_somf[:,:ncore,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_aaca)

        #h2-somf- ea terms
        h2_somf[:,nocc:,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_ecac)         
        h2_somf[:,nocc:,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_ceac)     
        h2_somf[:,nocc:,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_caec)     
        h2_somf[:,nocc:,ncore:ncore+ncas] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_eaaa)      
        h2_somf[:,nocc:,ncore:ncore+ncas] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_aeaa)
        h2_somf[:,nocc:,ncore:ncore+ncas] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_aaea)

    #h2-somf- ce terms
    h2_somf[:,:ncore,nocc:] += np.einsum('rs, xprqs->xpq', dm_c, v_soc_ccec)         
    h2_somf[:,:ncore,nocc:] -= 1.5*np.einsum('rs, xspqr->xpq', dm_c, v_soc_ccec)     
    h2_somf[:,:ncore,nocc:] += 1.5*np.einsum('rs, xsqpr->xpq', dm_c, v_soc_cecc)     
    h2_somf[:,:ncore,nocc:] += np.einsum('rs, xprqs->xpq', dm_a, v_soc_caea)      
    h2_somf[:,:ncore,nocc:] -= 1.5*np.einsum('rs, xspqr->xpq', dm_a, v_soc_acea)
    h2_somf[:,:ncore,nocc:] += 1.5*np.einsum('rs, xsqpr->xpq', dm_a, v_soc_aeca)

    #h2-somf - ac,ae,ec
    for comp in range(3):
        h2_somf[comp,nocc:,:ncore] = np.conj(h2_somf[comp,:ncore,nocc:]).T
        h2_somf[comp,ncore:ncore+ncas,:ncore] = np.conj(h2_somf[comp,:ncore,ncore:ncore+ncas]).T
        if ncas > 0:
            h2_somf[comp,ncore:ncore+ncas,nocc:] = np.conj(h2_somf[comp,nocc:,ncore:ncore+ncas]).T
    
    del v_soc_aaaa,v_soc_acac,v_soc_caac,v_soc_caca,v_soc_acca,v_soc_cccc,v_soc_ecec,v_soc_ceec,v_soc_eaea,v_soc_aeea,v_soc_ccac,v_soc_cacc,v_soc_caaa,v_soc_acaa,v_soc_aaca,v_soc_caec,v_soc_ceac,v_soc_aaea,v_soc_aeaa,v_soc_ecac,v_soc_eaaa,v_soc_ccec,v_soc_cecc,v_soc_caea,v_soc_acea,v_soc_aeca
    import gc
    gc.collect()
    
    # Build complete h_somf with all subspaces:
    method.h_somf = np.zeros((3,nmo,nmo),dtype='complex')
    for i in range(3):
        method.h_somf[i] = -h1_soc[i] + h2_somf[i]

    return method.h_somf

def transform_2e_integrals_soc(mol, mo1, mo2, mo3, mo4):

        from pyscf import ao2mo
        from scipy import constants
        # Build 2e-SOC SSO integrals: Physicist notation
        int_2e_sso = ao2mo.kernel(mol, (mo1, mo2, mo3, mo4), intor='int2e_p1vxp1_sph', comp=3, aosym="s1")
        int_2e_sso = int_2e_sso.reshape(3, mo1.shape[1],mo2.shape[1],mo3.shape[1],mo4.shape[1])
        int_2e_sso = int_2e_sso.transpose(0,1,3,2,4)
        int_2e_sso = (0.5j*int_2e_sso)*((constants.alpha)**2)
        return int_2e_sso

  #From interface of prisim_beta for SOC calculation
    def compute_rdm_ca_si(self, bra, ket, bra_ne, ket_ne = None):

        if ket_ne is None:
            ket_ne = bra_ne

        ncas = self.ncas

        rdm_aa, rdm_ab, rdm_ba, rdm_bb = 4 * (None, )

        # AA and BB
        #if (bra_ne == ket_ne):
        #    rdm_aa, rdm_bb = self.trans_rdm1s(bra, ket, ncas, bra_ne)
        #    rdm_aa = rdm_aa.T.copy()
        #    rdm_bb = rdm_bb.T.copy()

        #NEW AA:
        if (bra_ne == ket_ne):
            a_bra, a_bra_ne = self.apply_a(bra, ncas, bra_ne, "a")
            a_ket, a_ket_ne = self.apply_a(ket, ncas, ket_ne, "a")
            if a_bra is not None:
                a_bra = a_bra.reshape(ncas, -1)
                a_ket = a_ket.reshape(ncas, -1)
                rdm_aa = np.dot(a_bra, a_ket.T)

            b_bra, b_bra_ne = self.apply_a(bra, ncas, bra_ne, "b")
            b_ket, b_ket_ne = self.apply_a(ket, ncas, ket_ne, "b")
            if b_bra is not None:
                b_bra = b_bra.reshape(ncas, -1)
                b_ket = b_ket.reshape(ncas, -1)
                rdm_bb = np.dot(b_bra, b_ket.T)

        # AB
        if ((bra_ne[0] - 1, bra_ne[1]) == (ket_ne[0], ket_ne[1] - 1)):
            a_bra, a_bra_ne = self.apply_a(bra, ncas, bra_ne, "a")
            b_ket, b_ket_ne = self.apply_a(ket, ncas, ket_ne, "b")
            if a_bra is not None:
                a_bra = a_bra.reshape(ncas, -1)
                b_ket = b_ket.reshape(ncas, -1)
                rdm_ab = np.dot(a_bra, b_ket.T)

        # BA
        if ((bra_ne[0], bra_ne[1] - 1) == (ket_ne[0] - 1, ket_ne[1])):
            b_bra, b_bra_ne = self.apply_a(bra, ncas, bra_ne, "b")
            a_ket, a_ket_ne = self.apply_a(ket, ncas, ket_ne, "a")
            if b_bra is not None:
                b_bra = b_bra.reshape(ncas, -1)
                a_ket = a_ket.reshape(ncas, -1)
                rdm_ba = np.dot(b_bra, a_ket.T)

        return rdm_aa, rdm_ab, rdm_ba, rdm_bb
    
    def apply_a(self, psi, ncas, nelecas, spin):

        psi_list = []
        psi_ne = None

        for y in range(ncas):
            y_psi, y_psi_ne = None, None
            if spin[0] == "a":
                y_psi, y_psi_ne = self.act_des_a(psi, ncas, nelecas, y)
            else:
                y_psi, y_psi_ne = self.act_des_b(psi, ncas, nelecas, y)
            psi_list.append(y_psi)
            psi_ne = y_psi_ne

        psi_list = self.extract_vectors(psi_list, ncas, 1)

        return psi_list, psi_ne

    # Act annihilation operator (alpha spin) from prisim_beta
    def act_des_a(self, wfn, ncas, nelec, orb):

        if (wfn is not None) and (nelec[0] > 0):
            a_wfn = self.des_a(wfn, ncas, nelec, orb)
            a_wfn_ne = (nelec[0] - 1, nelec[1])
        else:
            a_wfn = None
            a_wfn_ne = None

        return a_wfn, a_wfn_ne

    # Act annihilation operator (beta spin) from prisim_beta
    def act_des_b(self, wfn, ncas, nelec, orb):

        if (wfn is not None) and (nelec[1] > 0):
            a_wfn = self.des_b(wfn, ncas, nelec, orb)
            a_wfn_ne = (nelec[0], nelec[1] - 1)
        else:
            a_wfn = None
            a_wfn_ne = None

        return a_wfn, a_wfn_ne
    
    # Convert list of CI vectors into a numpy array from prisim_beta
    def extract_vectors(self, vec_list, ncas, dim):

        if (vec_list[0] is not None):
            ndim_a = vec_list[0].shape[0]
            ndim_b = vec_list[0].shape[1]
            vec_list = np.array(vec_list)
            if dim == 1:
                vec_list = vec_list.reshape(ncas, ndim_a, ndim_b).copy()
            elif dim == 2:
                vec_list = vec_list.reshape(ncas, ncas, ndim_a, ndim_b).transpose(1,0,2,3).copy()
            elif dim == 3:
                vec_list = vec_list.reshape(ncas, ncas, ncas, ndim_a, ndim_b).transpose(2,1,0,3,4).copy()
            elif dim == 4:
                vec_list = vec_list.reshape(ncas, ncas, ncas, ncas, ndim_a, ndim_b).transpose(3,2,1,0,4,5).copy()
            else:
                raise Exception("Unknown dimension")
        else:
            vec_list = None

        return vec_list
    
    