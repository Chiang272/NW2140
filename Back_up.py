    
import numpy as np

#For understanding GIAO
def mag_dip(interface, rdm_sf, S, origin_type = 'charge'):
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

    cput0 = (logger.process_clock(), logger.perf_counter())
    time_0 = time.time()

    interface.log.info("Calculating magnetic dipole moment...")
    mf = interface.mf
    mo = interface.mo
    # An embedded calculation supplies the full molecule and its orbitals in the AO basis.
    ao2emb = getattr(interface, 'emb_ao2emb', None)
    mol = interface.emb_mol if ao2emb is not None else mf.mol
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
    if isinstance(origin_type, str):
        origin_type = origin_type.lower()

    if origin_type == 'charge':
        origin = [ 0, 0 ,0]
        total_charge = 0
        for atm in range(mol.natm):
            origin += mol.atom_coord(atm) * mol.atom_charge(atm)
            total_charge += mol.atom_charge(atm)
        origin = origin / total_charge
        interface.log.info("Coordinate system origin (charge, Bohr) = %s", origin) 
        mol.set_common_orig(origin)
        l1_ao = -1j * mol.intor('cint1e_cg_irxp_sph', comp=3)

    elif origin_type == 'atom1':
        interface.log.info("Coordinate system origin (atom1, Bohr) = %s", mol.atom_coord(0))
        mol.set_common_orig(mol.atom_coord(0))
        l1_ao = -1j * mol.intor('cint1e_cg_irxp_sph', comp=3)
    
    elif origin_type == 'giao':
        interface.log.info("Using GIAO to compute gauge-invariant g-tensor...")
        l1_ao = -1j * mol.intor('int1e_giao_irjxp_sph', comp=3)#, hermi=2)

        #Fore l1_ao Hermitian by using lower triangle
        for k in range(3):
            l1_ao[k] = np.tril(l1_ao[k], k=0) + np.tril(l1_ao[k], k=-1).conj().T

        for k in range(3):
            print(f"Component {k}")
            print("l1_ao Hermitian error:",
            np.linalg.norm(l1_ao[k] - l1_ao[k].conj().T))
        print("\n")

        print("l1_ao diag all are zero?")
        for k in range(3):
            print(k, np.allclose(np.diag(l1_ao[k]), 0, atol=1e-7, rtol=0))

        #print(l1_ao)



    else:
        interface.log.info("Coordinate system origin (Bohr) = %s", origin_type)
        mol.set_common_orig(origin_type)
        l1_ao = -1j * mol.intor('cint1e_cg_irxp_sph', comp=3)
    
    if ao2emb is not None:
        l1_ao = np.einsum('pi,xpq,qj->xij', ao2emb, l1_ao, ao2emb)

    # AO -> MO basis:
    l1_mo = np.einsum('xpq,pi,qj->xij',l1_ao,mo,mo) 
    l_mat = np.zeros((3,n_micro_states,n_micro_states), dtype='complex')

    time_2 = time.time()
    
    #print("Compute full L_mat")
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            #if J>=I:
            if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                i = I_total[I]
                j = I_total[J]

                rdm_mo = rdm_sf[i,j]
                l_mat[0,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[0])
                l_mat[1,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[1])
                l_mat[2,I,J] = np.einsum('ij,ij',rdm_mo,l1_mo[2])

    #for k in range(3):
    #    l_mat[k] = np.diag(np.diag(l_mat[k])) + np.triu(l_mat[k], k=1) + np.triu(l_mat[k], k=1).conj().T
        #Avoid diag is imaginary
        #l_mat[k] =  -1j * l_mat[k] 

    for k in range(3):
        print(f"Component {k}")
        print("l_mat Hermitian error:",
        np.linalg.norm(l_mat[k] - l_mat[k].conj().T))
    print("\n")
    print(l_mat)
    time_3 = time.time()

    #calculate magnetic dipole moment (without spin-orbit coupling)
    Mu_sf = l_mat + s_mat * interface.g_free_elec 
    #interface.log.timer0("total magnetic dipole calculation", *cput0)

    print ("   Total magnetic dipole calculation:   %f sec" % (time.time() - time_0))
    print ("   S part:   %f sec" % (time_1 - time_0))
    print ("   l_mo part:   %f sec" % (time_2 - time_1))
    print ("   L_mo part:   %f sec" % (time_3 - time_2))

    return Mu_sf

#Should be same like osc_strength_general, can put it in interface to run. 
def osc_strength_general_2(self, en, rdm_mo, S_total, ms_total, I_evec_soc=None, gs_index = 0):
    ncore = self.ncore 
    dip_mom_ao = self.dip_mom_ao
    mo_coeff = self.mo
    nmo = self.nmo
    ncas = self.ncas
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
    
    return osc_total

def osc_strength_general(interface, en, rdm_mo, I_evec_soc=None, gs_index = 0):
    ncore = interface.ncore 
    dip_mom_ao = interface.dip_mom_ao
    mo_coeff = interface.mo
    nmo = interface.nmo
    ncas = interface.ncas
    dip_mom_mo = np.zeros_like(dip_mom_ao)
    n_states = len(en)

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
    for state in range(gs_index + 1, n_states):
        # Reset final transformed RDM
        rdm_qd = np.zeros((nmo, nmo),dtype='complex')
        # Looping over states i,j    
        for i in range(n_states):
            for j in range(n_states):
                I = I_total[i]
                J = I_total[j]
                rdm_qd += np.conj(evec_soc)[i, state] * rdm_mo[I,J] * evec_soc[j, gs_index]
        # Create Dipole Moment Operator with RDM
        dip_evec_x = np.einsum('pq,pq', dip_mom_mo[0], rdm_qd)
        dip_evec_y = np.einsum('pq,pq', dip_mom_mo[1], rdm_qd)
        dip_evec_z = np.einsum('pq,pq', dip_mom_mo[2], rdm_qd)

        osc_x = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_x)*dip_evec_x)
        osc_y = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_y)*dip_evec_y)
        osc_z = ((2/3)*(en[state] - en[gs_index]))*(np.conj(dip_evec_z)*dip_evec_z)
        # Add Dipole Moment Components
        osc_total.append((osc_x + osc_y + osc_z).real)
    return osc_total