import os
import tempfile
import sys
import numpy as np

import prism.lib.logger as logger
import prism.lib.numpy_helper as np_helper
from functools import reduce
import prism.nevpt.integrals as integrals

from pyscf import fci
import pyscf.lo
import pyscf.mcscf

#Test git push 

def local_orb_casci(mol,mf,mc):

    #Localize Orbital
    print("\nLocalizing Orbital...")
    mo_cas = mc.mo_coeff[:,mc.ncore:mc.ncore + mc.ncas]
    loc_orb = pyscf.lo.Boys(mol, mo_cas).kernel()
    #molden.from_mo(mol, 'boys.molden', loc_orb)
    mo_new = mc.mo_coeff.copy()
    mo_new[:,mc.ncore:mc.ncore + mc.ncas] = loc_orb

    #Computing CASCI...
    print("\nComputing CASCI...")
    mc_casci = pyscf.mcscf.CASCI(mf, mc.ncas, mc.nelecas, ncore = mc.ncore)
    mc_casci.fcisolver = fci.direct_spin1.FCISolver(mf.mol)
    if hasattr(mc, "e_states"):
        print("State-averge reference")
        mc_casci.fcisolver.nroots = len(mc.e_states)
    else:
        print("State-specific reference")
        mc_casci.fcisolver.nroots = 1
    mc_casci_results = mc_casci.casci(mo_coeff=mo_new)
    #molden.from_mo(mol, 'test.molden', mc_casci.mo_coeff)
    if hasattr(mc, "e_states"):
        if np.allclose(mc.e_states, mc_casci.e_tot, atol=1e-6): # np.abs(mc.e_states - mc_casci.e_tot) > 1e-6:
            print("mc.e_states=",mc.e_states)
            print("mc_casci.e_tot=",mc_casci.e_tot)
            print("CASCI host same energy")
        else:
            raise Exception("CASCI change energy")
    else:
        if np.allclose(mc.e_tot, mc_casci.e_tot, atol=1e-6): # np.abs(mc.e_states - mc_casci.e_tot) > 1e-6:
            print("mc.e_tot=", mc.e_tot)
            print("mc_casci.e_tot=", mc_casci.e_tot)
            print("CASCI host same energy")
        else:
            raise Exception("CASCI change energy")

    return  mc_casci, mo_new

def h_eff_1e_ip(nevpt, index_ref = 4):
    print("Update ref wfn with IP...")
    ncas  =  nevpt.ncas
    interface = nevpt.interface
    #will change
    wfn = nevpt.ref_wfn
    #print("wfn_type=", wfn[0].shape)
    ref_nelecas = nevpt.ref_nelecas
    e_ref = nevpt.e_ref 
    ref_wfn_spin_mult = nevpt.ref_wfn_spin_mult
    ref_wfn_deg = nevpt.ref_wfn_deg
    e_ref_cas = nevpt.e_ref_cas
    ref_wfn_spin_mult = nevpt.ref_wfn_spin_mult
    #MO
    ncore = nevpt.ncore
    ncas = nevpt.ncas
    nocc = nevpt.nocc
    mo = nevpt.mo
    mo_c = mo[:, :ncore].copy()
    mo_a = mo[:, ncore:nocc].copy()
    mo_e = mo[:, nocc:].copy()



    print("Using No.", str(index_ref ) , "state")
    i = index_ref -1
    bra = wfn[i]
    ket = wfn[i]
    bra_ne = ref_nelecas[i]
    ket_ne = ref_nelecas[i]
    e_core = e_ref[i] - e_ref_cas[i]

    #a_bra, a_bra_ne = interface.apply_a(bra, ncas, bra_ne, "a")
    a_ket, a_ket_ne = interface.apply_a(ket, ncas, ket_ne, "a")
    
    #orthogonalize wfn:
    a_ket_orth = GS_orth(nevpt, a_ket)

    #Construct Dyall Hamiltion
    e_zero = 0
    from prism.nevpt import integrals
    h1e = reduce(np.dot, (nevpt.mo.T, nevpt.interface.h1e_ao, nevpt.mo))
    ccaa = integrals.transform_2e_chem_incore(interface, mo_c, mo_c, mo_a, mo_a)
    aaaa = integrals.transform_2e_chem_incore(interface, mo_a, mo_a, mo_a, mo_a)
    caac = integrals.transform_2e_chem_incore(interface, mo_c, mo_a, mo_a, mo_c)
    h1eff_aa = integrals.compute_effective_1e(nevpt, h1e[ncore:nocc, ncore:nocc], ccaa, caac)
    
    #print(aaaa.shape)

    # Apply Hamiltonian on a vector: (H - E_0) |vec>
    #def apply_H(self, h1eff_act, eri, nelectron, e_zero, vec)
    
    a_ket_orth_H = np.zeros_like(a_ket_orth)
    for i in range(ncas):
        a_ket_orth_H[i] = interface.apply_H(h1eff_aa, aaaa, a_ket_ne, e_zero, a_ket_orth[i])

    a_ket_orth_H_reshape = a_ket_orth_H.reshape(ncas, -1)
    a_ket_orth_reshape = a_ket_orth.reshape(ncas, -1)
    H_dyall = a_ket_orth_reshape @ a_ket_orth_H_reshape.T
    H_dyall += np.eye(ncas) * e_core
    nevpt.H_dyall = H_dyall
    print(H_dyall)


    #test interface.apply_H
    #ket_H = interface.apply_H(h1eff_aa, aaaa, ket_ne, e_zero, ket)
    #ket_H_reshape = ket_H.reshape(1, -1)
    #ket_reshape           = ket.reshape(1, -1)
    #print(ket_reshape @ ket_H_reshape.T)
    #print("finish")
    #exit()

    #make sure orthgonal
    #AAA = a_ket_orth.reshape(ncas, -1)
    #rdm_aa = AAA @ AAA.T
    #print("make sure orth")   
    #print(rdm_aa)
    #exit()

    #Update
    ref_wfn_new = []
    ref_nelecas_new = []
    e_ref_new = []
    ref_wfn_deg_new = [] #np.ones(ncas)
    e_ref_cas_new = []
    ref_wfn_spin_mult_new = []

    for i in range(ncas):
        ref_wfn_new.append(a_ket_orth[i])
        ref_nelecas_new.append(a_ket_ne)
        e_ref_new.append(H_dyall[i,i]) #e_ref[0])
        ref_wfn_deg_new.append(1)
        e_ref_cas_new.append(H_dyall[i,i] - e_core) #e_ref_cas[0])
        spin_sq = fci.spin_op.spin_square(a_ket_orth[i], ncas, a_ket_ne)[0]
        print(str(i+1) + "spin_sq=" , spin_sq)
        spin = round((-1) + (np.sqrt(1 + 4 * spin_sq))) / 2
        spin_mult = int(round((2 * spin) + 1))
        ref_wfn_spin_mult_new.append(spin_mult)

    nevpt.ref_wfn = ref_wfn_new
    nevpt.ref_nelecas = ref_nelecas_new
    nevpt.e_ref  = e_ref_new
    nevpt.ref_wfn_deg  = ref_wfn_deg_new
    nevpt.e_ref_cas = e_ref_cas_new
    nevpt.ref_wfn_spin_mult = ref_wfn_spin_mult_new

def h_eff_1e_ea(nevpt, index_ref = 4):
    print("Update ref wfn with EA...")
    ncas  =  nevpt.ncas
    interface = nevpt.interface
    #will change
    wfn = nevpt.ref_wfn
    #print("wfn_type=", wfn[0].shape)
    ref_nelecas = nevpt.ref_nelecas
    e_ref = nevpt.e_ref 
    ref_wfn_spin_mult = nevpt.ref_wfn_spin_mult
    ref_wfn_deg = nevpt.ref_wfn_deg
    e_ref_cas = nevpt.e_ref_cas
    ref_wfn_spin_mult = nevpt.ref_wfn_spin_mult
    #MO
    ncore = nevpt.ncore
    ncas = nevpt.ncas
    nocc = nevpt.nocc
    mo = nevpt.mo
    mo_c = mo[:, :ncore].copy()
    mo_a = mo[:, ncore:nocc].copy()
    mo_e = mo[:, nocc:].copy()



    print("Using No.", str(index_ref ) , "state")
    i = index_ref -1
    bra = wfn[i]
    ket = wfn[i]
    bra_ne = ref_nelecas[i]
    ket_ne = ref_nelecas[i]
    e_core = e_ref[i] - e_ref_cas[i]

    #a_bra, a_bra_ne = interface.apply_a(bra, ncas, bra_ne, "a")
    a_ket, a_ket_ne = interface.apply_cre_a(ket, ncas, ket_ne, "a")
    
    #orthogonalize wfn:
    a_ket_orth = GS_orth(nevpt, a_ket)

    #Construct Dyall Hamiltion
    e_zero = 0
    from prism.nevpt import integrals
    h1e = reduce(np.dot, (nevpt.mo.T, nevpt.interface.h1e_ao, nevpt.mo))
    ccaa = integrals.transform_2e_chem_incore(interface, mo_c, mo_c, mo_a, mo_a)
    aaaa = integrals.transform_2e_chem_incore(interface, mo_a, mo_a, mo_a, mo_a)
    caac = integrals.transform_2e_chem_incore(interface, mo_c, mo_a, mo_a, mo_c)
    h1eff_aa = integrals.compute_effective_1e(nevpt, h1e[ncore:nocc, ncore:nocc], ccaa, caac)
    
    #print(aaaa.shape)

    # Apply Hamiltonian on a vector: (H - E_0) |vec>
    #def apply_H(self, h1eff_act, eri, nelectron, e_zero, vec)
    
    a_ket_orth_H = np.zeros_like(a_ket_orth)
    for i in range(ncas):
        a_ket_orth_H[i] = interface.apply_H(h1eff_aa, aaaa, a_ket_ne, e_zero, a_ket_orth[i])

    a_ket_orth_H_reshape = a_ket_orth_H.reshape(ncas, -1)
    a_ket_orth_reshape = a_ket_orth.reshape(ncas, -1)
    H_dyall = a_ket_orth_reshape @ a_ket_orth_H_reshape.T
    H_dyall += np.eye(ncas) * e_core
    nevpt.H_dyall = H_dyall
    print("H_dyall=")
    print(H_dyall)


    #test interface.apply_H
    #ket_H = interface.apply_H(h1eff_aa, aaaa, ket_ne, e_zero, ket)
    #ket_H_reshape = ket_H.reshape(1, -1)
    #ket_reshape           = ket.reshape(1, -1)
    #print(ket_reshape @ ket_H_reshape.T)
    #print("finish")
    #exit()

    #make sure orthgonal
    #AAA = a_ket_orth.reshape(ncas, -1)
    #rdm_aa = AAA @ AAA.T
    #print("make sure orth")   
    #print(rdm_aa)
    #exit()

    #Update
    ref_wfn_new = []
    ref_nelecas_new = []
    e_ref_new = []
    ref_wfn_deg_new = [] #np.ones(ncas)
    e_ref_cas_new = []
    ref_wfn_spin_mult_new = []

    for i in range(ncas):
        ref_wfn_new.append(a_ket_orth[i])
        ref_nelecas_new.append(a_ket_ne)
        e_ref_new.append(H_dyall[i,i]) #e_ref[0])
        ref_wfn_deg_new.append(1)
        e_ref_cas_new.append(H_dyall[i,i] - e_core) #e_ref_cas[0])
        spin_sq = fci.spin_op.spin_square(a_ket_orth[i], ncas, a_ket_ne)[0]
        print(str(i+1) + "spin_sq=" , spin_sq)
        spin = round((-1) + (np.sqrt(1 + 4 * spin_sq))) / 2
        spin_mult = int(round((2 * spin) + 1))
        ref_wfn_spin_mult_new.append(spin_mult)

    nevpt.ref_wfn = ref_wfn_new
    nevpt.ref_nelecas = ref_nelecas_new
    nevpt.e_ref  = e_ref_new
    nevpt.ref_wfn_deg  = ref_wfn_deg_new
    nevpt.e_ref_cas = e_ref_cas_new
    nevpt.ref_wfn_spin_mult = ref_wfn_spin_mult_new

    

def GS_orth(nevpt,wfn):
    print("\nEmploying Gram–Schmidt process...")
    ncas = len(wfn)
    n_aplha = len(wfn[0])
    n_beta  = len(wfn[0,0])

    wfn = wfn.reshape(ncas, -1)

    wfn_oth = np.zeros((ncas,len(wfn[0])))

    wfn_oth[0] =  wfn[0] / np.sqrt( wfn[0] @  wfn[0])

    for k in range(ncas-1):
        k += 1
        P = 0 
        for m in range(k):
            P += (wfn_oth[m] @ wfn[k])/(wfn_oth[m] @ wfn_oth[m]) * wfn_oth[m]

        wfn_oth[k] = wfn[k] - P

        #Normalization
        wfn_oth[k] = wfn_oth[k] /  np.sqrt( wfn_oth[k] @  wfn_oth[k])

    #check whether wfn_oth or not
    #print("check whether wfn_oth or not")
    #print(wfn_oth @ wfn_oth.T)
    
    wfn_oth = wfn_oth.reshape(ncas,n_aplha,n_beta) 

    return wfn_oth

def compute_S12_m1(rdm_aa, ignore_print = True):

    ncas_so = len(rdm_aa)
    #rdm_ca_so = mr_adc.rdm_so.ca

    S_m1 = rdm_aa.copy()

    s_thresh = 1e-6
    S_eval, S_evec = np.linalg.eigh(S_m1)
    S_ind_nonzero = np.where(S_eval > s_thresh)[0]

    S_inv_eval = 1.0/np.sqrt(S_eval[S_ind_nonzero])
    S_evec = S_evec[:, S_ind_nonzero]

    S_m1_12_inv = np.dot(S_evec, np.diag(S_inv_eval))

    if not ignore_print:
        print ("Dimension of the [-1] orthonormalized subspace:   %d" % S_eval[S_ind_nonzero].shape[0])
        if len(S_ind_nonzero) > 0:
            print ("Smallest eigenvalue of the [-1] overlap metric:   %e" % np.amin(S_eval[S_ind_nonzero]))

    return S_m1_12_inv

def h_coupling_ao(method, atom_frag = 0):
    ncore = method.ncore
    interface = method.interface
    ncas = method.ncas
    nextern = method.nextern
    nmo = method.nmo
    mo = method.mo
    mol = method.interface.mol
    aoslices = mol.aoslice_by_atom()
    #ao_loc = mol.ao_loc_nr()
    print(aoslices)
    nao_metal =  aoslices[atom_frag,3] 
    print("nao_metal=", nao_metal)

    h1e_ao = mol.intor('cint1e_kin_sph') + mol.intor('cint1e_nuc_sph')
    v2e_ao = mol.intor('cint2e_sph').reshape((len(mo[:,0]),)*4) #chemist notation
    ovlp = mol.intor('cint1e_ovlp_sph')
    
    ref_nelecas = method.ref_nelecas
    ref_wfn = method.ref_wfn

    I = 0
    #rdm = np.zeros((nmo, nmo))
    rdm_ca, rdm_ccaa, rdm_cccaaa = method.interface.compute_rdm123(ref_wfn[I], ref_wfn[I], ref_nelecas[I])

    
    #############NO
    #occ_ca, evec_rdm = np.linalg.eigh(rdm_ca)
    #idx = np.argsort(occ_ca)[::-1]  # from big to small
    #occ_ca = occ_ca[idx]
    #evec_rdm = evec_rdm[:, idx]
    #print("occ_ca=",occ_ca)

    ##Update MO and rdm
    #mo[:, ncore:ncore+ncas] = mo[:, ncore:ncore+ncas] @ evec_rdm
    #rdm = np.zeros((nmo, nmo))
    #rdm[ncore:ncore + ncas, ncore:ncore + ncas] = np.diag(occ_ca)
    #rdm[:ncore, :ncore] = 2 * np.identity(ncore) 
    
    ##Compute h1e and v2e in new MO basis:
    #h1e_mo = np.einsum('ab,ai,bj->ij',h1e_ao,mo,mo)
    #v2e_mo = np.einsum('abcd,ai,bj,ck,dl->ijkl',v2e_ao,mo,mo,mo,mo)

    #H1_v2e = np.einsum('ls,uvsl->uv', rdm, v2e_mo) - np.einsum('ls,ulsv->uv', rdm, v2e_mo)

    #H1_eff = h1e_mo + v2e_mo
    #print(rdm) 
    #print(H1_eff)
    ##############NO

    #####AO
    rdm = np.zeros((nmo, nmo))
    rdm[ncore:ncore + ncas, ncore:ncore + ncas] = rdm_ca
    rdm[:ncore, :ncore] = 2 * np.identity(ncore) 

    method.rdm_order = 2 
    rdms = method.make_rdm1(type = "ss")
    gs_1rdm = rdms[0]
    
    #rdm =gs_1rdm
    rdm_ao = np.einsum('ai,ib,bj->aj',mo,rdm,mo.T) 
    H1_v2e_ao = np.einsum('ls,uvsl->uv', rdm_ao, v2e_ao) - np.einsum('ls,ulsv->uv', rdm_ao, v2e_ao)
    H1_eff_ao = h1e_ao + H1_v2e_ao
    H1_eff_ao_final = np.einsum('pq,pq->pq', H1_eff_ao, rdm_ao)


    #############NO
    #occ_ca, evec_rdm = np.linalg.eigh(rdm_ca)
    #idx = np.argsort(occ_ca)[::-1]  # from big to small
    #occ_ca = occ_ca[idx]
    #evec_rdm = evec_rdm[:, idx]
    #print("occ_ca=",occ_ca)

    #compute Natural MO and their rdm
    #mo_no = mo.copy()
    #mo_no[:, ncore:ncore+ncas] = mo[:, ncore:ncore+ncas] @ evec_rdm
    #rdm_no = np.zeros((nmo, nmo))
    #rdm_no[ncore:ncore + ncas, ncore:ncore + ncas] = np.diag(occ_ca)
    #rdm_no[:ncore, :ncore] = 2 * np.identity(ncore) 

    #transform H1_eff_ao to H1_eff_no
    #H1_eff_no = np.einsum('ab,ai,bj->ij', H1_eff_ao, mo_no, mo_no)

    #H1_eff_no_final = np.einsum('pq,pq->pq', H1_eff_no, rdm_no)

    #H1_eff_no = np.einsum('ab,ai,bj->ij', H1_eff_ao, mo_no, mo)
    #H1_eff_no_final = np.einsum('pq,pq->pq', H1_eff_no, rdm_)



    #Use casscf "mo"
    print("Compute v2e_mo....")
    #v2e_mo = integrals.transform_2e_chem_incore(method.interface, mo, mo, mo, mo, compacted=False)
    #h1e_mo =  reduce(np.dot, (mo.T, h1e_ao, mo)) 
    #integrals.transform_integrals_1e(method)
    #h1e_mo = method.h1e
    #H1_eff_mo = h1e_mo + np.einsum('ls,uvsl->uv', rdm, v2e_mo) - np.einsum('ls,ulsv->uv', rdm, v2e_mo)
    #H1_eff_mo_final = np.einsum('pq,pq->pq', H1_eff_mo, rdm)

    #transform in AO basis
    #H1_eff_ao_final = ovlp @ mo @ H1_eff_mo_final @ mo.T @ ovlp
    
    #print(H1_eff_mo_final)
    np.set_printoptions(
    threshold=np.inf,     
    precision=4,          
    suppress=True,
    linewidth=100000,         
    )
    #print(mo.T@ ovlp @ mo)
    print("H1_eff_ao_final=")
    print(H1_eff_ao_final)

    #Localize...
    H1_center = H1_eff_ao_final[0: nao_metal, 0: nao_metal]
    H1_ligand = H1_eff_ao_final[nao_metal: , nao_metal:]
    ovlp_cneter = ovlp[0: nao_metal, 0: nao_metal]
    ovlp_ligand = ovlp[nao_metal: , nao_metal:]

    #diagonlize...
    s_center, s_evec_center = np.linalg.eigh(ovlp_cneter)
    s_ligand, s_evec_ligand = np.linalg.eigh(ovlp_ligand)

    s_inv_center = 1.0/np.sqrt(s_center)
    s_inv_ligand = 1.0/np.sqrt(s_ligand)
    X_center =  s_evec_center @ np.diag(s_inv_center)
    X_ligand =  s_evec_center @ np.diag(s_inv_ligand)

    H1_center_2 = X_center.T @ H1_center @ X_center
    H1_ligand_2 = X_ligand.T @ H1_ligand @ X_ligand

    en_center, evec_center_2 = np.linalg.eigh(H1_center_2)
    en_ligand, evec_ligand_2 = np.linalg.eigh(H1_ligand_2)

    evec_center = X_center @ evec_center_2
    evec_ligand = X_ligand @ evec_ligand_2

    evec_total = np.zeros((nmo,nmo))


    evec_total[0: nao_metal, 0: nao_metal] = evec_center
    evec_total[nao_metal: , nao_metal:] = evec_ligand
    H1_local = np.einsum('ai,ib,bj->aj',np.conj(evec_total).T , H1_eff_ao_final , evec_total)
    S_local = np.einsum('ai,ib,bj->aj',np.conj(evec_total).T , ovlp , evec_total)

    input_file = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    np.savetxt("H1_local_" + str(input_file)  + ".csv", H1_local[0: nao_metal, nao_metal:], delimiter=",")

    np.savetxt("S_local_" + str(input_file)  + ".csv", S_local, delimiter=",")

    evec_center_ao = evec_total[:, 0: nao_metal] #mo[:,0: nao_metal] @ evec_center 
    evec_ligand_ao = evec_total[:, nao_metal:] #mo[:,nao_metal:] @ evec_ligand

    filename_center = f"{input_file}_center.molden"
    with open(filename_center, "w") as f:
        interface.molden.header(mol, f)
        interface.molden.orbital_coeff(mol, f, evec_center_ao)

    filename_ligand = f"{input_file}_ligand.molden"
    with open(filename_ligand, "w") as f:
        interface.molden.header(mol, f)
        interface.molden.orbital_coeff(mol, f, evec_ligand_ao)

    #print(H1_eff_mo)





    #print(H1_eff_ao) 
    print("finish!!!")

def h_coupling_nao(method, atom_frag = 0):
    ncore = method.ncore
    interface = method.interface
    mf = interface.mf
    ncas = method.ncas
    nextern = method.nextern
    nmo = method.nmo
    mo = method.mo
    mol = method.interface.mol
    aoslices = mol.aoslice_by_atom()
    #ao_loc = mol.ao_loc_nr()
    print(aoslices)
    nao_metal =  aoslices[atom_frag,3] 
    print("nao_metal=", nao_metal)

    h1e_ao = mol.intor('cint1e_kin_sph') + mol.intor('cint1e_nuc_sph')
    v2e_ao = mol.intor('cint2e_sph').reshape((len(mo[:,0]),)*4) #chemist notation
    ovlp = mol.intor('cint1e_ovlp_sph')
    

    I = 0
    #rdm = np.zeros((nmo, nmo))
    ref_nelecas = method.ref_nelecas
    ref_wfn = method.ref_wfn
    rdm_ca, rdm_ccaa, rdm_cccaaa = method.interface.compute_rdm123(ref_wfn[I], ref_wfn[I], ref_nelecas[I])
    
    rdm = np.zeros((nmo, nmo))
    rdm[ncore:ncore + ncas, ncore:ncore + ncas] = rdm_ca
    rdm[:ncore, :ncore] = 2 * np.identity(ncore) 
    rdm_ao = np.einsum('ai,ib,bj->aj',mo,rdm,mo.T) 
    H1_v2e_ao = np.einsum('ls,uvsl->uv', rdm_ao, v2e_ao) - np.einsum('ls,ulsv->uv', rdm_ao, v2e_ao)
    H1_eff_ao = h1e_ao + H1_v2e_ao
    H1_eff_ao_final = np.einsum('pq,pq->pq', H1_eff_ao, rdm_ao)

    #transform in NAO basis
    C_nao = pyscf.lo.orth_ao(mf, 'nao')
    H1_eff_nao_final = C_nao.T @ H1_eff_ao_final @ C_nao
    #print(H1_eff_mo_final)
    np.set_printoptions(
    threshold=np.inf,     
    precision=4,          
    suppress=True,
    linewidth=100000,         
    )
    #print(mo.T@ ovlp @ mo)
    print("NAO result:")
    print("H1_eff_nao_final=")
    print(H1_eff_nao_final)
    
    exit()

    #Localize...
    H1_center = H1_eff_ao_final[0: nao_metal, 0: nao_metal]
    H1_ligand = H1_eff_ao_final[nao_metal: , nao_metal:]
    ovlp_cneter = ovlp[0: nao_metal, 0: nao_metal]
    ovlp_ligand = ovlp[nao_metal: , nao_metal:]

    #diagonlize...
    s_center, s_evec_center = np.linalg.eigh(ovlp_cneter)
    s_ligand, s_evec_ligand = np.linalg.eigh(ovlp_ligand)

    s_inv_center = 1.0/np.sqrt(s_center)
    s_inv_ligand = 1.0/np.sqrt(s_ligand)
    X_center =  s_evec_center @ np.diag(s_inv_center)
    X_ligand =  s_evec_center @ np.diag(s_inv_ligand)

    H1_center_2 = X_center.T @ H1_center @ X_center
    H1_ligand_2 = X_ligand.T @ H1_ligand @ X_ligand

    en_center, evec_center_2 = np.linalg.eigh(H1_center_2)
    en_ligand, evec_ligand_2 = np.linalg.eigh(H1_ligand_2)

    evec_center = X_center @ evec_center_2
    evec_ligand = X_ligand @ evec_ligand_2

    evec_total = np.zeros((nmo,nmo))


    evec_total[0: nao_metal, 0: nao_metal] = evec_center
    evec_total[nao_metal: , nao_metal:] = evec_ligand
    H1_local = np.einsum('ai,ib,bj->aj',np.conj(evec_total).T , H1_eff_ao_final , evec_total)
    S_local = np.einsum('ai,ib,bj->aj',np.conj(evec_total).T , ovlp , evec_total)

    input_file = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    np.savetxt("H1_local_" + str(input_file)  + ".csv", H1_local[0: nao_metal, nao_metal:], delimiter=",")

    np.savetxt("S_local_" + str(input_file)  + ".csv", S_local, delimiter=",")

    evec_center_ao = evec_total[:, 0: nao_metal] #mo[:,0: nao_metal] @ evec_center 
    evec_ligand_ao = evec_total[:, nao_metal:] #mo[:,nao_metal:] @ evec_ligand

    filename_center = f"{input_file}_center.molden"
    with open(filename_center, "w") as f:
        interface.molden.header(mol, f)
        interface.molden.orbital_coeff(mol, f, evec_center_ao)

    filename_ligand = f"{input_file}_ligand.molden"
    with open(filename_ligand, "w") as f:
        interface.molden.header(mol, f)
        interface.molden.orbital_coeff(mol, f, evec_ligand_ao)

    #print(H1_eff_mo)





    #print(H1_eff_ao) 
    print("finish!!!")


#from interface
#from prism_beta
    def apply_cre_a(self, psi, ncas, nelecas, spin):

        psi_list = []
        psi_ne = None

        for y in range(ncas):
            y_psi, y_psi_ne = None, None
            if spin[0] == "a":
                y_psi, y_psi_ne = self.act_cre_a(psi, ncas, nelecas, y)
            else:
                y_psi, y_psi_ne = self.act_cre_b(psi, ncas, nelecas, y)
            psi_list.append(y_psi)
            psi_ne = y_psi_ne

        psi_list = self.extract_vectors(psi_list, ncas, 1)

        return psi_list, psi_ne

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

    #from prism_beta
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


    #from prism_beta
    # Apply Hamiltonian on a vector: (H - E_0) |vec>
    def apply_H(self, h1eff_act, eri, nelectron, e_zero, vec):

        ncas = eri.shape[0]

        from pyscf import fci
        h_eri = fci.direct_spin1.absorb_h1e(h1eff_act.copy(), eri, ncas, nelectron, 0.5)
        temp = fci.direct_spin1.contract_2e(h_eri, vec, ncas, nelectron)
        ham_vec = temp - e_zero*vec

        return ham_vec



#from qd_nevpt.py
#   if method.compute_coupling:
#       H_dyall_off = method.H_dyall - np.diag(np.diagonal(method.H_dyall))
#       print("h_eff=")
#       print(h_eff)
#       print("H_dyall_off=")
#       print(H_dyall_off)
#       print("total=")
#       method.Heff_1e = h_eff + H_dyall_off 
#       print(method.Heff_1e)
#       h_eff = method.Heff_1e