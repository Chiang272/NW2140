import sys
import os
import numpy as np

from functools import reduce
from sympy.physics.quantum.cg import CG

import prism.lib.logger as logger

def state_interaction_soc(interface, en, rdm_aabb, S, ms, soc = "breit-pauli", verbose = 4):
    print("USing NW2140")
    cput0 = (logger.process_clock(), logger.perf_counter())
    interface.log.info("Performing state-interaction spin–orbit coupling calculation within spin-free framework...")
    nmo = interface.nmo
    mo = interface.mo
    mo_a = interface.mo_a
    mo_b = interface.mo_b

    nstate = len(en)

    #Make sure SOC flag:
    soc = soc.lower()
    if (soc=="breit-pauli" or soc=="bp"):
        soc_name = "BP"
    
    elif(soc=="x2c-1" or soc=="dkh1"):
        interface.log.info("\nNote that SOC Hamiltionian is sf-X2C-1e+so-DKH1 instead of usual DKH. \n")  
        soc_name = "sf-X2C-1e+so-DKH1"
    
    elif(soc=="x2c-2" or soc=="dkh2"):
        raise Exception("The sf-X2C-1e+so-DKH2 implementation in Prism is still incomplete.")
    
    else:
        raise Exception("Incorrect SOC flag in input file!!")
        
    interface.log.info("Calculating Wigner 1-RDM...")
    rdm_wigner = np.zeros((nstate,nstate,nmo,nmo), dtype='complex')
    for I in range(nstate):
        for J in range(nstate):
            cg = CG(S[J], ms[J], 1, 0, S[I], ms[I]).doit()
            cg = float(cg)
            if np.abs(cg) > 1e-5:               
                T_z = 1/np.sqrt(2) * (rdm_aabb[0,I,J] - rdm_aabb[1,I,J]) / cg
                rdm_wigner[I,J] = T_z       
            
    # Get SOC integrals:
    rdm1mo = np.zeros((nmo,nmo))
    for I in range(nstate):
        rdm_aa_ao = np.einsum('ai,ib,bj->aj',mo_a,rdm_aabb[0,I,I],mo_a.T)
        rdm_bb_ao = np.einsum('ai,ib,bj->aj',mo_b,rdm_aabb[1,I,I],mo_b.T)
        rdm1mo += (rdm_aa_ao + rdm_bb_ao) / nstate
    rdm1ao =  rdm1mo #np.einsum('ai,ib,bj->aj',mo,rdm1mo,mo.T) 

    import prism.libsoc.general_somf 
    h_soc = prism.libsoc.general_somf.get_soc_integrals(interface, soc, rdm1ao)
    
    h1_plus = (h_soc[0] + (1j*h_soc[1])) 
    h1_minus = (h_soc[0] - (1j*h_soc[1])) 
    h1_zero = h_soc[2]

    H_minus = np.einsum('pq,ijpq->ij',h1_minus,rdm_wigner) * (-1/2)
    H_zero = np.einsum('pq,ijpq->ij',h1_zero,rdm_wigner) / np.sqrt(2)
    H_plus = np.einsum('pq,ijpq->ij',h1_plus,rdm_wigner) / 2

    # Calculate quantum number 
    S_total = []
    ms_total = []
    multiplicity = []
    I_total = []
    E_spinstate = []
    for i in range(nstate):
        n = int(S[i]*2 + 1)
        multiplicity.append(n)
        for j in range(n):
            S_total.append(S[i])
            m = S[i]-j
            ms_total.append(m)
            I_total.append(i)
            E_spinstate.append(en[i])
            
    nstate_total = len(S_total)

    # Forming SOC Hamiltonian using WE-Theorem:
    HSOC = np.zeros((nstate_total,nstate_total),dtype='complex')
    for I in range(nstate_total):
        for J in  range(nstate_total):
            m_dif = ms_total[I] - ms_total[J]
            m_dif = int(np.round(m_dif))

            if m_dif == 0:
                cg = CG(S_total[J],ms_total[J], 1, 0, S_total[I],ms_total[I]).doit()
                cg = float(cg)
                HSOC[I,J] = cg * H_zero[I_total[I],I_total[J]]

            if m_dif == 1:
                cg = CG(S_total[J],ms_total[J], 1, 1, S_total[I],ms_total[I]).doit()
                cg = float(cg)
                HSOC[I,J] = cg * H_minus[I_total[I],I_total[J]]
            
            if m_dif == -1:
                cg = CG(S_total[J],ms_total[J], 1, -1, S_total[I],ms_total[I]).doit()
                cg = float(cg)
                HSOC[I,J] = cg * H_plus[I_total[I],I_total[J]]

    H_sf = np.diag(E_spinstate).astype('complex')
    en_soc, evec_soc = np.linalg.eigh(HSOC+H_sf)

    sys.stdout.flush()
    interface.log.timer0("total %s calculation" % soc_name, *cput0)

    return en_soc, evec_soc


def gtensor(interface, evec_soc, rdm_sf, S, target_index = 1, origin_type = 'charge'):
    ge = interface.g_free_elec

    interface.log.info("\nTarget State index = %s", target_index)
    target_index -= 1

    S_target = S[target_index]
    target_multiplicity = int(2*S_target+1)

    if (target_multiplicity == 1):
        interface.log.info("Skip g-tensor calculation due to multiplicity=1")
        G_sq_en = np.array([ge, ge, ge])
        G_evec  = np.identity(3)
        return G_sq_en, G_evec
    
    #Colloect Kramer_pair
    target_index_soc = 0
    if target_index >= 1:
        for i in range(target_index):
            target_index_soc += int(2*S[i]+1)
    Kramer_pair  = evec_soc[:,target_index_soc:target_index_soc+target_multiplicity] 

    interface.log.info("Micro state index: %s to %s", target_index_soc+1, (target_index_soc+target_multiplicity))
    interface.log.info("Calculating g-tensor for multiplicity = %s", target_multiplicity)

    # Calculate magnetic dipole moment
    Mu = mag_dip(interface, rdm_sf, S, origin_type)

    # Define old J
    Hab_old = np.einsum('ai,kib,bj->kaj',np.conj(Kramer_pair).T, Mu, Kramer_pair)
 
    # J in new Kramer_pair basis (Use Jz to transform...)
    z_en, z_evec = np.linalg.eigh(Hab_old[2])
    Hab_new = np.einsum('ai,kib,bj->kaj',np.conj(z_evec).T ,Hab_old, z_evec)
    Hab = Hab_new
 
    g=np.zeros([3,3])
    for i in range(3):
      g[i,0] = np.real(Hab[i,0,1]) *2/np.sqrt(S_target*2)
      g[i,1] = np.imag(Hab[i,0,1]) *(-2)/np.sqrt(S_target*2)
      g[i,2] = np.real(Hab[i,0,0])/S_target
    
    G = np.einsum('km,lm->kl',g,g)
    interface.log.extra("g=")
    interface.log.extra("%s", np.array2string(g, precision=6, suppress_small=True))
    interface.log.extra("G=")
    interface.log.extra("%s", np.array2string(G, precision=6, suppress_small=True))

    G_en, G_evec = np.linalg.eigh(G)
    G_sq_en = np.sqrt(G_en)

    interface.log.info("%14.6f, %14.6f, %14.6f" % (G_sq_en[0], G_sq_en[1], G_sq_en[2]))
    interface.log.info("%14.6f, %14.6f, %14.6f (g-shift)" % (G_sq_en[0] - ge, G_sq_en[1] - ge, G_sq_en[2] - ge))
    interface.log.info("%14.3f, %14.3f, %14.3f (g-shift, ppt)" % (1000 * (G_sq_en[0] - ge), 1000 * (G_sq_en[1] - ge), 1000 * (G_sq_en[2] - ge)))

    return G_sq_en, G_evec


def mag_dip(interface, rdm_sf, S, origin_type = 'charge'):
    interface.log.info("Calculating magnetic dipole moment...")
    mf = interface.mf
    mo = interface.mo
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

    ###L part########
    if isinstance(origin_type, str):
        origin_type = origin_type.lower()

    if origin_type == 'charge':
        origin = [ 0, 0 ,0]
        total_charge = 0
        for atm in range(mf.mol.natm):
            origin += mf.mol.atom_coord(atm) * mf.mol.atom_charge(atm)
            total_charge += mf.mol.atom_charge(atm)
        origin = origin / total_charge
        interface.log.info("Coordinate system origin (charge, Bohr) = %s", origin) 
        mf.mol.set_common_orig(origin)
        l1_ao = -1j * mf.mol.intor('cint1e_cg_irxp_sph', comp=3)

    elif origin_type == 'atom1':
        interface.log.info("Coordinate system origin (atom1, Bohr) = %s", mf.mol.atom_coord(0))
        mf.mol.set_common_orig(mf.mol.atom_coord(0))
        l1_ao = -1j * mf.mol.intor('cint1e_cg_irxp_sph', comp=3)
    
    elif origin_type == 'giao':
        interface.log.info("Using GIAO to compute gauge-invariant g-tensor...")
        l1_ao = -1j * mf.mol.intor('int1e_giao_irjxp_sph', comp=3)

    else:
        interface.log.info("Coordinate system origin (Bohr) = %s", origin_type)
        mf.mol.set_common_orig(origin_type)
        l1_ao = -1j * mf.mol.intor('cint1e_cg_irxp_sph', comp=3)
    
    # AO -> MO basis:
    l1_mo = np.einsum('xpq,pi,qj->xij',l1_ao,mo,mo) 
    l_mat = np.zeros((3,n_micro_states,n_micro_states), dtype='complex')
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            if J>=I:
                if  (np.abs(S_total[I]-S_total[J])<1e-8) and (np.abs(ms_total[I]-ms_total[J])<1e-8):
                    i = I_total[I]
                    j = I_total[J]
  
                    rdm_mo = rdm_sf[i,j]
                    l_mat[0,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[0])
                    l_mat[1,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[1])
                    l_mat[2,I,J] += np.einsum('ij,ij',rdm_mo,l1_mo[2])

    l_mat[0] = l_mat[0] + np.conj(l_mat[0]).T
    l_mat[1] = l_mat[1] + np.conj(l_mat[1]).T
    l_mat[2] = l_mat[2] + np.conj(l_mat[2]).T

    #calculate magnetic dipole moment (without spin-orbit coupling)
    Mu = l_mat + s_mat * interface.g_free_elec 

    return Mu