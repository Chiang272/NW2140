import numpy as np

def compute_1rdm(nevpt,t1, t1_0):

    ncore = nevpt.ncore 
    n_micro_states = sum(nevpt.ref_wfn_deg)
    ncas = nevpt.ncas
    mo_coeff = nevpt.mo
    einsum = nevpt.interface.einsum
    einsum_type = nevpt.interface.einsum_type
    nmo = nevpt.nmo
    ncas = nevpt.ncas
    nextern = nevpt.nextern
    
    rdm_mo = np.zeros((nmo, nmo))

 

    # Compute the effective Hamiltonian matrix elements
    for I in range(n_micro_states):
        for J in range(n_micro_states):
            # Compute transition density matrices
            trdm_ca, trdm_ccaa, trdm_cccaaa = nevpt.interface.compute_rdm123(nevpt.ref_wfn[I], nevpt.ref_wfn[J], nevpt.ref_nelecas[I])

            # 0.5 * < Psi_I | V * T | Psi_J >
            t1_caea = t1[J].caea
            t1_caae = t1[J].caae
            t1_caaa = t1[J].caaa
            t1_aaae = t1[J].aaae
            t1_ccae = t1[J].ccae
            t1_ccaa = t1[J].ccaa
