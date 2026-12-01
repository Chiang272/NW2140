import numpy as np

print("##################################")
print("##################################")
print("##################################")
print("   Runing NW2140's make_rdm1      ")
print("##################################")
print("##################################")
print("##################################")

def make_rdm1_eigenvectors_ip(adc, L, R):


    L = np.array(L).ravel()
    R = np.array(R).ravel()

    nocc_a = adc.nocc_a
    nocc_b = adc.nocc_b
    nvir_a = adc.nvir_a
    nvir_b = adc.nvir_b
    nmo_a = nocc_a + nvir_a
    nmo_b = nocc_b + nvir_b

    occ_list_a = range(nocc_a)
    occ_list_b = range(nocc_b)

    t2_1_a = adc.t2[0][0][:]
    t2_1_ab = adc.t2[0][1][:]
    t2_1_b = adc.t2[0][2][:]
    if adc.t1[0][0] is not None:
        t1_2_a = adc.t1[0][0][:]
        t1_2_b = adc.t1[0][1][:]
    else:
        t1_2_a = np.zeros((nocc_a, nvir_a))
        t1_2_b = np.zeros((nocc_b, nvir_b))

    ij_ind_a = np.tril_indices(nocc_a, k=-1)
    ij_ind_b = np.tril_indices(nocc_b, k=-1)
    n_singles_a = nocc_a
    n_singles_b = nocc_b
    n_doubles_aaa = nocc_a * (nocc_a - 1) * nvir_a // 2
    n_doubles_bab = nvir_b * nocc_a * nocc_b
    n_doubles_aba = nvir_a * nocc_b * nocc_a
    n_doubles_bbb = nocc_b * (nocc_b - 1) * nvir_b // 2

    s_a = 0
    f_a = n_singles_a
    s_b = f_a
    f_b = s_b + n_singles_b
    s_aaa = f_b
    f_aaa = s_aaa + n_doubles_aaa
    s_bab = f_aaa
    f_bab = s_bab + n_doubles_bab
    s_aba = f_bab
    f_aba = s_aba + n_doubles_aba
    s_bbb = f_aba
    f_bbb = s_bbb + n_doubles_bbb

    rdm1_a  = np.zeros((nmo_a,nmo_a))
    rdm1_b  = np.zeros((nmo_b,nmo_b))

    L_a = L[s_a:f_a]
    L_b = L[s_b:f_b]
    L_aaa = L[s_aaa:f_aaa]
    L_bab = L[s_bab:f_bab]
    L_aba = L[s_aba:f_aba]
    L_bbb = L[s_bbb:f_bbb]

    R_a = R[s_a:f_a]
    R_b = R[s_b:f_b]
    R_aaa = R[s_aaa:f_aaa]
    R_bab = R[s_bab:f_bab]
    R_aba = R[s_aba:f_aba]
    R_bbb = R[s_bbb:f_bbb]

    L_aaa = L_aaa.reshape(nvir_a,-1)
    L_bbb = L_bbb.reshape(nvir_b,-1)
    L_aaa_u = None
    L_aaa_u = np.zeros((nvir_a,nocc_a,nocc_a))
    L_aaa_u[:,ij_ind_a[0],ij_ind_a[1]]= L_aaa.copy()
    L_aaa_u[:,ij_ind_a[1],ij_ind_a[0]]= -L_aaa.copy()

    L_bbb_u = None
    L_bbb_u = np.zeros((nvir_b,nocc_b,nocc_b))
    L_bbb_u[:,ij_ind_b[0],ij_ind_b[1]]= L_bbb.copy()
    L_bbb_u[:,ij_ind_b[1],ij_ind_b[0]]= -L_bbb.copy()

    L_aba = L_aba.reshape(nvir_a,nocc_a,nocc_b)
    L_bab = L_bab.reshape(nvir_b,nocc_b,nocc_a)


    R_aaa = R_aaa.reshape(nvir_a,-1)
    R_bbb = R_bbb.reshape(nvir_b,-1)
    R_aaa_u = None
    R_aaa_u = np.zeros((nvir_a,nocc_a,nocc_a))
    R_aaa_u[:,ij_ind_a[0],ij_ind_a[1]]= R_aaa.copy()
    R_aaa_u[:,ij_ind_a[1],ij_ind_a[0]]= -R_aaa.copy()

    R_bbb_u = None
    R_bbb_u = np.zeros((nvir_b,nocc_b,nocc_b))
    R_bbb_u[:,ij_ind_b[0],ij_ind_b[1]]= R_bbb.copy()
    R_bbb_u[:,ij_ind_b[1],ij_ind_b[0]]= -R_bbb.copy()

    R_aba = R_aba.reshape(nvir_a,nocc_a,nocc_b)
    R_bab = R_bab.reshape(nvir_b,nocc_b,nocc_a)

# block- ij
    rdm1_a[occ_list_a,occ_list_a] =  np.einsum('m,m->',L_a,R_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('i,j->ij',L_a,R_a,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += np.einsum('m,m->',L_b,R_b,optimize=True)

    rdm1_b[occ_list_b,occ_list_b] =  np.einsum('m,m->',L_b,R_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('i,j->ij',L_b,R_b,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += np.einsum('m,m->',L_a,R_a,optimize=True)

    rdm1_a[occ_list_a,occ_list_a] += 0.5*np.einsum('etu,etu->',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += np.einsum('etu,etu->',L_bab,R_bab,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += np.einsum('etu,etu->',L_aba,R_aba,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += 0.5*np.einsum('etu,etu->',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('eti,etj->ij',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('eti,etj->ij',L_bab,R_bab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('eit,ejt->ij',L_aba,R_aba,optimize=True)

    rdm1_b[occ_list_b,occ_list_b] += 0.5*np.einsum('etu,etu->',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += np.einsum('etu,etu->',L_bab,R_bab,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += np.einsum('etu,etu->',L_aba,R_aba,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += 0.5*np.einsum('etu,etu->',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('eti,etj->ij',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('eti,etj->ij',L_aba,R_aba,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('eit,ejt->ij',L_bab,R_bab,optimize=True)

    rdm1_a[:nocc_a,:nocc_a] -= 0.5* \
        np.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= 0.5* \
        np.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_a,t2_1_a,optimize=True)

    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('g,g,jhcd,ihcd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= np.einsum('g,g,jhcd,ihcd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.5* \
        np.einsum('g,h,jgcd,ihcd->ij', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += np.einsum('g,h,jgcd,ihcd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.25* \
        np.einsum('g,j,ghcd,ihcd->ij',L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.5* \
        np.einsum('g,j,ghcd,ihcd->ij',L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.25* \
        np.einsum('g,i,jhcd,ghcd->ij',R_a,L_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.5* \
        np.einsum('g,i,jhcd,ghcd->ij',R_a,L_a,t2_1_ab,t2_1_ab,optimize=True)

    rdm1_b[:nocc_b,:nocc_b] -= 0.5* \
        np.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= 0.5* \
        np.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_b,t2_1_b,optimize=True)

    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= np.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.5* \
        np.einsum('g,h,jgcd,ihcd->ij', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += np.einsum('g,h,gjcd,hicd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.25* \
        np.einsum('g,j,ghcd,ihcd->ij',L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.5* \
        np.einsum('g,j,hgcd,hicd->ij',L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.25* \
        np.einsum('g,i,jhcd,ghcd->ij',R_b,L_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.5* \
        np.einsum('g,i,hjcd,hgcd->ij',R_b,L_b,t2_1_ab,t2_1_ab,optimize=True)

# block- ab

    rdm1_a[nocc_a:,nocc_a:] = 0.5*np.einsum('atu,btu->ab', L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += np.einsum('atu,btu->ab', L_aba,R_aba,optimize=True)

    rdm1_b[nocc_b:,nocc_b:] = 0.5*np.einsum('atu,btu->ab', L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += np.einsum('atu,btu->ab', L_bab,R_bab,optimize=True)

    rdm1_a[nocc_a:,nocc_a:] += 0.5* \
        np.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += 0.5* \
        np.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += np.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += np.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= np.einsum('g,h,hmbc,gmac->ab', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= np.einsum('g,h,hmbc,gmac->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= np.einsum('g,h,mhbc,mgac->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)

    rdm1_b[nocc_b:,nocc_b:] += 0.5* \
        np.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += 0.5* \
        np.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += np.einsum('g,g,hmcb,hmca->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += np.einsum('g,g,hmcb,hmca->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= np.einsum('g,h,hmbc,gmac->ab', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= np.einsum('g,h,mhcb,mgca->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= np.einsum('g,h,hmcb,gmca->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)

# G^100#### block- ia
    rdm1_a[:nocc_a,nocc_a:] = -np.einsum('n,ani->ia', R_a,L_aaa_u,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += np.einsum('n,ain->ia', R_b,L_aba,optimize=True)

    rdm1_b[:nocc_b,nocc_b:] = -np.einsum('n,ani->ia', R_b,L_bbb_u,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += np.einsum('n,ain->ia', R_a,L_bab,optimize=True)

    rdm1_a[:nocc_a,nocc_a:] -= np.einsum('g,cgh,ihac->ia', L_a,R_aaa_u,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += np.einsum('g,chg,ihac->ia', L_a,R_bab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += np.einsum('g,chg,ihac->ia', L_b,R_aba,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] -= np.einsum('g,cgh,ihac->ia', L_b,R_bbb_u,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += 0.5*np.einsum('i,cgh,ghac->ia', L_a,R_aaa_u,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] -= np.einsum('i,chg,ghac->ia', L_a,R_bab,t2_1_ab,optimize=True)

    rdm1_b[:nocc_b,nocc_b:] -= np.einsum('g,cgh,ihac->ia', L_b,R_bbb_u,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += np.einsum('g,chg,hica->ia', L_b,R_aba,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += np.einsum('g,chg,hica->ia', L_a,R_bab,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] -= np.einsum('g,cgh,hica->ia', L_a,R_aaa_u,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += 0.5*np.einsum('i,cgh,ghac->ia', L_b,R_bbb_u,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] -= np.einsum('i,chg,hgca->ia', L_b,R_aba,t2_1_ab,optimize=True)

    rdm1_a[:nocc_a,nocc_a:] += np.einsum('g,g,ia->ia', L_a,R_a,t1_2_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += np.einsum('g,g,ia->ia', L_b,R_b,t1_2_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] -= np.einsum('g,i,ga->ia', R_a,L_a,t1_2_a,optimize=True)

    rdm1_b[:nocc_b,nocc_b:] += np.einsum('g,g,ia->ia', L_b,R_b,t1_2_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += np.einsum('g,g,ia->ia', L_a,R_a,t1_2_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] -= np.einsum('g,i,ga->ia', R_b,L_b,t1_2_b,optimize=True)

# block- ai
    rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
    rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    ####### ADC(3) SPIN ADAPTED EXCITED STATE OPDM WITH SQA ################
    if adc.method == "adc(3)":
        # Redundant Variables used for names from SQA
        t2_2_a = adc.t2[1][0][:]
        t2_2_ab = adc.t2[1][1][:]
        t2_2_b = adc.t2[1][2][:]
        if adc.t1[1][0] is not None:
            t1_3_a = adc.t1[1][0][:]
            t1_3_b = adc.t1[1][1][:]
        else:
            t1_3_a = np.zeros((nocc_a, nvir_a))
            t1_3_b = np.zeros((nocc_b, nvir_b))

        ###################################################

# block- ij
        ### 030 ###
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('J,i,Ijab,ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('J,i,ijab,Ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('i,I,Jjab,ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('i,I,ijab,Jjab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('i,i,Jjab,Ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('i,j,Iiab,Jjab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('i,j,Jjab,Iiab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('J,i,Ijab,ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('J,i,ijab,Ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('i,I,Jjab,ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('i,I,ijab,Jjab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,i,Jjab,Ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('i,i,Jjab,Ijab->IJ', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,i,Jjab,Ijab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('i,j,Iiab,Jjab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('i,j,Jjab,Iiab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,i,jIab,jJab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,i,jJab,jIab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('i,j,iIab,jJab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('i,j,jJab,iIab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('i,i,Jjab,Ijab->IJ', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('J,i,jIab,jiab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('J,i,jiab,jIab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('i,I,jJab,jiab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('i,I,jiab,jJab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,i,jIab,jJab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,i,jJab,jIab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('J,i,Ijab,ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('J,i,ijab,Ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('i,I,Jjab,ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('i,I,ijab,Jjab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('i,i,Jjab,Ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('i,j,Iiab,Jjab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('i,j,Jjab,Iiab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,aIi,Ja->IJ', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('aJi,i,Ia->IJ', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('aJi,i,Ia->IJ', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('i,aIi,Ja->IJ', L_b, R_aba, t1_2_a, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,aIi,Ja->IJ', L_a, R_bab, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('i,aIi,Ja->IJ', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('aJi,i,Ia->IJ', L_bab, R_a, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('aJi,i,Ia->IJ', L_bbb_u, R_b, t1_2_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#

# block- ab
        ### 030 ###
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('i,i,jkBa,jkAa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,ikBa,jkAa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,jkAa,ikBa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('i,i,jkBa,jkAa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,ikBa,jkAa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,jkAa,ikBa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('i,i,jkBa,jkAa->AB', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('i,i,jkBa,jkAa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,kiBa,kjAa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,j,kjAa,kiBa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('i,i,jkaA,jkaB->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('i,i,jkaB,jkaA->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,ikaB,jkaA->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,jkaA,ikaB->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('i,i,jkBa,jkAa->AB', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('i,i,jkaA,jkaB->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('i,i,jkaB,jkaA->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,kiaB,kjaA->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,kjaA,kiaB->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('i,i,jkBa,jkAa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,ikBa,jkAa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,j,jkAa,ikBa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('i,Bij,jA->AB', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('Aij,i,jB->AB', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('Aij,j,iB->AB', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('i,Bji,jA->AB', L_b, R_aba, t1_2_a, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('i,Bji,jA->AB', L_a, R_bab, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('i,Bij,jA->AB', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('Aij,j,iB->AB', L_bab, R_a, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('Aij,i,jB->AB', L_bbb_u, R_b, t1_2_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#
# block- ia
        ### 030 ###
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('i,I,iA->IA', L_a, R_a, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('i,i,IA->IA', L_a, R_a, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('i,i,IA->IA', L_b, R_b, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,j,ja,IiAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += np.einsum('i,i,IA->IA', L_a, R_a, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('i,I,iA->IA', L_b, R_b, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('i,i,IA->IA', L_b, R_b, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,i,ja,jIaA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,j,ja,iIaA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,I,ja,jiaA->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,i,ja,jIaA->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,I,ja,ijAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('aij,I,ijAa->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('aij,i,IjAa->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('aij,j,IiAa->IA', L_aba, R_b, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('aij,I,jiAa->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('aij,j,IiAa->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('aij,i,IjAa->IA', L_bbb_u, R_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * np.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,ajI,ikAb,kjba->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aji,IkAb,kjba->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,ajk,IiAb,kjba->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,ajI,ikAb,jkab->IA', L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aji,IkAb,jkab->IA', L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('i,Aji,jkab,Ikab->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('i,aIi,jkab,jkAb->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aji,jkab,IkAb->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,Aji,jkab,Ikab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aIj,kiAb,kjab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('i,aji,jkab,IkAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aij,IkAb,kjba->IA',
                                                    L_b, R_bbb_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('i,aij,IkAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('aij,i,jIaA->IA', L_aaa_u, R_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('aij,I,ijaA->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('aij,j,iIaA->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('aij,j,IiAa->IA', L_bab, R_a, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('aij,I,ijAa->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('aij,i,IjAa->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aij,jkab,kIbA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('i,ajk,jkab,iIbA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,Aji,kjab,kIab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,Ajk,iIab,kjab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aIi,jkba,jkbA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aIj,ikbA,jkba->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aji,kjba,kIbA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,ajk,iIbA,kjba->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('i,Aji,jkab,Ikab->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('i,aIi,jkab,jkAb->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aji,jkab,IkAb->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,ajI,jkab,kibA->IA', L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aji,jkab,kIbA->IA', L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,ajI,jkab,ikAb->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aji,jkab,IkAb->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,ajk,jkab,IiAb->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,Aij,kjab,kIab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aIi,jkba,jkbA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aIj,kibA,kjba->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aij,kjba,kIbA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * np.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('i,aij,jkab,IkAb->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#
# block- ai
        rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
        rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    return (rdm1_a, rdm1_b)


def make_rdm1_eigenvectors_ea(adc, L, R):

    L = np.array(L).ravel()
    R = np.array(R).ravel()

    nocc_a = adc.nocc_a
    nocc_b = adc.nocc_b
    nvir_a = adc.nvir_a
    nvir_b = adc.nvir_b
    nmo_a = nocc_a + nvir_a
    nmo_b = nocc_b + nvir_b

    occ_list_a = range(nocc_a)
    occ_list_b = range(nocc_b)

    t2_1_a = adc.t2[0][0][:]
    t2_1_ab = adc.t2[0][1][:]
    t2_1_b = adc.t2[0][2][:]
    if adc.t1[0][0] is not None:
        t1_2_a = adc.t1[0][0][:]
        t1_2_b = adc.t1[0][1][:]
    else:
        t1_2_a = np.zeros((nocc_a, nvir_a))
        t1_2_b = np.zeros((nocc_b, nvir_b))

    ab_ind_a = np.tril_indices(nvir_a, k=-1)
    ab_ind_b = np.tril_indices(nvir_b, k=-1)
    n_singles_a = nvir_a
    n_singles_b = nvir_b
    n_doubles_aaa = nvir_a * (nvir_a - 1) * nocc_a // 2
    n_doubles_bab = nocc_b * nvir_a * nvir_b
    n_doubles_aba = nocc_a * nvir_b * nvir_a
    n_doubles_bbb = nvir_b * (nvir_b - 1) * nocc_b // 2

    s_a = 0
    f_a = n_singles_a
    s_b = f_a
    f_b = s_b + n_singles_b
    s_aaa = f_b
    f_aaa = s_aaa + n_doubles_aaa
    s_bab = f_aaa
    f_bab = s_bab + n_doubles_bab
    s_aba = f_bab
    f_aba = s_aba + n_doubles_aba
    s_bbb = f_aba
    f_bbb = s_bbb + n_doubles_bbb

    rdm1_a  = np.zeros((nmo_a,nmo_a))
    rdm1_b  = np.zeros((nmo_b,nmo_b))

    L_a = L[s_a:f_a]
    L_b = L[s_b:f_b]
    L_aaa = L[s_aaa:f_aaa]
    L_bab = L[s_bab:f_bab]
    L_aba = L[s_aba:f_aba]
    L_bbb = L[s_bbb:f_bbb]

    R_a = R[s_a:f_a]
    R_b = R[s_b:f_b]
    R_aaa = R[s_aaa:f_aaa]
    R_bab = R[s_bab:f_bab]
    R_aba = R[s_aba:f_aba]
    R_bbb = R[s_bbb:f_bbb]

    L_aaa = L_aaa.reshape(nocc_a,-1)
    L_bbb = L_bbb.reshape(nocc_b,-1)
    L_aaa_u = None
    L_aaa_u = np.zeros((nocc_a,nvir_a,nvir_a))
    L_aaa_u[:,ab_ind_a[0],ab_ind_a[1]]= L_aaa.copy()
    L_aaa_u[:,ab_ind_a[1],ab_ind_a[0]]= -L_aaa.copy()

    L_bbb_u = None
    L_bbb_u = np.zeros((nocc_b,nvir_b,nvir_b))
    L_bbb_u[:,ab_ind_b[0],ab_ind_b[1]]= L_bbb.copy()
    L_bbb_u[:,ab_ind_b[1],ab_ind_b[0]]= -L_bbb.copy()

    L_aba = L_aba.reshape(nocc_a,nvir_b,nvir_a)
    L_bab = L_bab.reshape(nocc_b,nvir_a,nvir_b)


    R_aaa = R_aaa.reshape(nocc_a,-1)
    R_bbb = R_bbb.reshape(nocc_b,-1)
    R_aaa_u = None
    R_aaa_u = np.zeros((nocc_a,nvir_a,nvir_a))
    R_aaa_u[:,ab_ind_a[0],ab_ind_a[1]]= R_aaa.copy()
    R_aaa_u[:,ab_ind_a[1],ab_ind_a[0]]= -R_aaa.copy()

    R_bbb_u = None
    R_bbb_u = np.zeros((nocc_b,nvir_b,nvir_b))
    R_bbb_u[:,ab_ind_b[0],ab_ind_b[1]]= R_bbb.copy()
    R_bbb_u[:,ab_ind_b[1],ab_ind_b[0]]= -R_bbb.copy()

    R_aba = R_aba.reshape(nocc_a,nvir_b,nvir_a)
    R_bab = R_bab.reshape(nocc_b,nvir_a,nvir_b)

# block- ij
    rdm1_a[occ_list_a, occ_list_a]  = np.einsum('a,a->', L_a, R_a, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('a,a->', L_b, R_b, optimize = True)

    rdm1_b[occ_list_b, occ_list_b]  = np.einsum('a,a->', L_a, R_a, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('a,a->', L_b, R_b, optimize = True)

    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iiac,Jibc->IJ', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iiac,Jibc->IJ', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iica,Jicb->IJ', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iIbc,iJbc->IJ', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iIac,iJbc->IJ', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iIbc,iJbc->IJ', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iIca,iJcb->IJ', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,Iiac,Jibc->IJ', L_b, R_b, t2_1_b, t2_1_b, optimize = True)

    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jab,Iab->IJ', L_aaa_u, R_aaa_u, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('Jab,Iab->IJ', L_aba, R_aba, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += 1/2 * np.einsum('iab,iab->', L_aaa_u, R_aaa_u, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('iab,iab->', L_aba, R_aba, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('iab,iab->', L_bab, R_bab, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += 1/2 * np.einsum('iab,iab->', L_bbb_u, R_bbb_u, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('Jab,Iab->IJ', L_bab, R_bab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Jab,Iab->IJ', L_bbb_u, R_bbb_u, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += 1/2 * np.einsum('iab,iab->', L_aaa_u, R_aaa_u, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('iab,iab->', L_aba, R_aba, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('iab,iab->', L_bab, R_bab, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += 1/2 * np.einsum('iab,iab->', L_bbb_u, R_bbb_u, optimize = True)

# block- ab
    rdm1_a[nocc_a:, nocc_a:]  = np.einsum('A,B->AB', L_a, R_a, optimize = True)

    rdm1_b[nocc_b:, nocc_b:]  = np.einsum('A,B->AB', L_b, R_b, optimize = True)

    rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('A,a,ijab,ijBb->AB', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('a,B,ijab,ijAb->AB', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,b,ijBa,ijAb->AB', L_a, R_a, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('A,a,ijab,ijBb->AB', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,B,ijab,ijAb->AB', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('a,b,ijBa,ijAb->AB', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)

    rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbA,ijbB->AB', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('a,b,ijaB,ijbA->AB', L_a, R_a, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('A,a,ijba,ijbB->AB', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,B,ijba,ijbA->AB', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbA,ijbB->AB', L_b, R_b, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('A,a,ijab,ijBb->AB', L_b, R_b, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('a,B,ijab,ijAb->AB', L_b, R_b, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,b,ijBa,ijAb->AB', L_b, R_b, t2_1_b, t2_1_b, optimize = True)

    rdm1_a[nocc_a:, nocc_a:] += np.einsum('iAa,iBa->AB', L_aaa_u, R_aaa_u, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('iaA,iaB->AB', L_aba, R_aba, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('iAa,iBa->AB', L_bab, R_bab, optimize = True)

    rdm1_b[nocc_b:, nocc_b:] += np.einsum('iAa,iBa->AB', L_aba, R_aba, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('iaA,iaB->AB', L_bab, R_bab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('iAa,iBa->AB', L_bbb_u, R_bbb_u, optimize = True)

# G^100#### block- ia
    rdm1_a[:nocc_a, nocc_a:] =- np.einsum('a,A,Ia->IA', L_a, R_a, t1_2_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('a,a,IA->IA', L_a, R_a, t1_2_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('a,a,IA->IA', L_b, R_b, t1_2_a, optimize = True)

    rdm1_b[:nocc_b, nocc_b:]  = np.einsum('a,a,IA->IA', L_a, R_a, t1_2_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('a,A,Ia->IA', L_b, R_b, t1_2_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('a,a,IA->IA', L_b, R_b, t1_2_b, optimize = True)

    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('a,IAa->IA', L_a, R_aaa_u, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('a,IaA->IA', L_b, R_aba, optimize = True)

    rdm1_b[:nocc_b, nocc_b:] += np.einsum('a,IaA->IA', L_a, R_bab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('a,IAa->IA', L_b, R_bbb_u, optimize = True)

    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('iab,A,Iiab->IA', L_aaa_u, R_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_aaa_u, R_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_aba, R_b, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('iab,A,Iiab->IA', L_bab, R_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_bab, R_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_bbb_u, R_b, t2_1_ab, optimize = True)

    rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,iIbA->IA', L_aaa_u, R_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('iab,A,iIba->IA', L_aba, R_b, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,iIbA->IA', L_aba, R_b, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,IiAb->IA', L_bab, R_a, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('iab,A,Iiab->IA', L_bbb_u, R_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,IiAb->IA', L_bbb_u, R_b, t2_1_b, optimize = True)

# block- ai
    rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
    rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    ####### ADC(3) SPIN ADAPTED EXCITED STATE OPDM WITH SQA ################
    if adc.method == "adc(3)":
        # Redundant Variables used for names from SQA
        t2_2_a = adc.t2[1][0][:]
        t2_2_ab = adc.t2[1][1][:]
        t2_2_b = adc.t2[1][2][:]
        if adc.t1[1][0] is not None:
            t1_3_a = adc.t1[1][0][:]
            t1_3_b = adc.t1[1][1][:]
        else:
            t1_3_a = np.zeros((nocc_a, nvir_a))
            t1_3_b = np.zeros((nocc_b, nvir_b))

        ###################################################

# block- ij
        ### 030 ###
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Jibc,Iibc->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iiac,Jibc->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Jibc,Iiac->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Jibc,Iibc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iiac,Jibc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Jibc,Iiac->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,a,Jibc,Iibc->IJ', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,a,Jibc,Iibc->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Iica,Jicb->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('a,b,Jicb,Iica->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iIbc,iJbc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iJbc,iIbc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iIac,iJbc->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iJbc,iIac->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Jibc,Iibc->IJ', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iIbc,iJbc->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,a,iJbc,iIbc->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iIca,iJcb->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,iJcb,iIca->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Iibc,Jibc->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,a,Jibc,Iibc->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,Iiac,Jibc->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('a,b,Jibc,Iiac->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('a,Iab,Jb->IJ', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('a,Iba,Jb->IJ', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jab,a,Ib->IJ', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jab,b,Ia->IJ', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('Jab,a,Ib->IJ', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('a,Iab,Jb->IJ', L_b, R_aba, t1_2_a, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('a,Iab,Jb->IJ', L_a, R_bab, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('a,Iab,Jb->IJ', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('a,Iba,Jb->IJ', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('Jab,a,Ib->IJ', L_bab, R_a, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Jab,a,Ib->IJ', L_bbb_u, R_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Jab,b,Ia->IJ', L_bbb_u, R_b, t1_2_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#

# block- ab
        ### 030 ###
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('A,a,ijBb,ijab->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('A,a,ijab,ijBb->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('a,B,ijAb,ijab->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('a,B,ijab,ijAb->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijBb,ijAb->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,b,ijAb,ijBa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,b,ijBa,ijAb->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('A,a,ijBb,ijab->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('A,a,ijab,ijBb->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,B,ijAb,ijab->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,B,ijab,ijAb->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijBb,ijAb->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,a,ijBb,ijAb->AB', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,a,ijBb,ijAb->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('a,b,ijAb,ijBa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('a,b,ijBa,ijAb->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbA,ijbB->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbB,ijbA->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('a,b,ijaB,ijbA->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('a,b,ijbA,ijaB->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijBb,ijAb->AB', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('A,a,ijbB,ijba->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('A,a,ijba,ijbB->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,B,ijbA,ijba->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,B,ijba,ijbA->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbA,ijbB->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,a,ijbB,ijbA->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('A,a,ijBb,ijab->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('A,a,ijab,ijBb->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('a,B,ijAb,ijab->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('a,B,ijab,ijAb->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijAb,ijBb->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,a,ijBb,ijAb->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,b,ijAb,ijBa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,b,ijBa,ijAb->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('a,iBa,iA->AB', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('a,iaB,iA->AB', L_a, R_aaa_u, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iAa,a,iB->AB', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iaA,a,iB->AB', L_aaa_u, R_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('iaA,a,iB->AB', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('a,iaB,iA->AB', L_b, R_aba, t1_2_a, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('a,iaB,iA->AB', L_a, R_bab, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('a,iBa,iA->AB', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('a,iaB,iA->AB', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('iaA,a,iB->AB', L_bab, R_a, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iAa,a,iB->AB', L_bbb_u, R_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iaA,a,iB->AB', L_bbb_u, R_b, t1_2_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#
# block- ia
        ### 030 ###
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('a,A,Ia->IA', L_a, R_a, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('a,a,IA->IA', L_a, R_a, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('a,a,IA->IA', L_b, R_b, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,A,ib,Iiab->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,b,ib,IiAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,A,ib,Iiab->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_b, R_b, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,b,ib,IiAa->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += np.einsum('a,a,IA->IA', L_a, R_a, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('a,A,Ia->IA', L_b, R_b, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('a,a,IA->IA', L_b, R_b, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,a,ib,iIbA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,b,ib,iIaA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_a, R_a, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,A,ib,iIba->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,a,ib,iIbA->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,A,ib,Iiab->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,a,ib,IiAb->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,b,ib,IiAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('iab,A,Iiab->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('iab,a,IiAb->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('iab,b,IiAa->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_aba, R_b, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('iab,A,Iiab->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('iab,a,IiAb->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('iab,a,IiAb->IA', L_bbb_u, R_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('iab,b,IiAa->IA', L_bbb_u, R_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/8 * np.einsum('a,Iab,ijbc,ijAc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * np.einsum('a,Iba,ijbc,ijAc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/8 * np.einsum('a,Ibc,ijAa,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * np.einsum('a,iAa,ijbc,Ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iAb,Ijac,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/8 * np.einsum('a,iaA,ijbc,Ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,iab,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,ibA,Ijac,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iba,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,ibc,IjAa,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,Iab,ijbc,ijAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,Iba,ijbc,ijAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,iAa,ijbc,Ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iAb,Ijac,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iaA,ijbc,Ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,iab,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,ibA,Ijac,ijbc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iba,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,iAb,Ijac,jicb->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,iab,IjAc,jicb->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,ibc,IjAa,jibc->IA', L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,iAb,Ijac,ijbc->IA', L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,iab,IjAc,ijbc->IA', L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,Iab,ijbc,ijAc->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iaA,ijbc,Ijbc->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,iab,ijbc,IjAc->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,Iab,ijbc,ijAc->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,Ibc,ijAa,ijcb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,iaA,ijbc,Ijbc->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,iab,ijbc,IjAc->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('a,ibA,Ijca,ijcb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('a,ibc,IjAa,ijcb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,iab,IjAc,jicb->IA',
                                                    L_b, R_bbb_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iba,IjAc,jicb->IA',
                                                    L_b, R_bbb_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,iab,IjAc,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('a,iba,IjAc,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('a,ibc,IjAa,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('iab,a,iIbA->IA', L_aaa_u, R_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('iab,b,iIaA->IA', L_aaa_u, R_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('iab,A,iIba->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,iIbA->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('iab,a,IiAb->IA', L_bab, R_a, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('iab,A,Iiab->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('iab,a,IiAb->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('iab,b,IiAa->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,iab,ijbc,jIcA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iba,ijbc,jIcA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,ibc,ijbc,jIaA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,iab,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iba,ijbc,IjAc->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,Iab,ijcb,ijcA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,Ibc,ijaA,ijbc->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,iaA,jibc,jIbc->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,iab,jicb,jIcA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,ibA,jIac,jibc->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,ibc,jIaA,jibc->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,Iab,ijbc,ijAc->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iaA,ijbc,Ijbc->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,iab,ijbc,IjAc->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,iAb,ijbc,jIca->IA', L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,iab,ijbc,jIcA->IA', L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,iAb,ijbc,Ijac->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('a,iab,ijbc,IjAc->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('a,ibc,ijcb,IjAa->IA', L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,Iab,ijcb,ijcA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,Iba,ijcb,ijcA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,iAa,jibc,jIbc->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iAb,jIca,jicb->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iaA,jibc,jIbc->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,iab,jicb,jIcA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,ibA,jIca,jicb->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iba,jicb,jIcA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/8 * np.einsum('a,Iab,ijbc,ijAc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * np.einsum('a,Iba,ijbc,ijAc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/8 * np.einsum('a,Ibc,ijAa,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * np.einsum('a,iAa,ijbc,Ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iAb,Ijac,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/8 * np.einsum('a,iaA,ijbc,Ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,iab,ijbc,IjAc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,ibA,Ijac,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('a,iba,ijbc,IjAc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('a,ibc,IjAa,ijbc->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)

# block- ai
        rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
        rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    return (rdm1_a, rdm1_b)


def make_rdm1_eigenvectors_ee(adc, L, R):

    L = np.array(L).ravel()
    R = np.array(R).ravel()

    t2_1_a = adc.t2[0][0][:]
    t2_1_ab = adc.t2[0][1][:]
    t2_1_b = adc.t2[0][2][:]

    nocc_a = adc.nocc_a
    nocc_b = adc.nocc_b
    nvir_a = adc.nvir_a
    nvir_b = adc.nvir_b
    nmo_a = nocc_a + nvir_a
    nmo_b = nocc_b + nvir_b

    occ_list_a = range(nocc_a)
    occ_list_b = range(nocc_b)

    if adc.f_ov is None:
        f_ov_a = np.zeros((nocc_a, nvir_a))
        f_ov_b = np.zeros((nocc_b, nvir_b))
        t1_1_a = np.zeros((nocc_a, nvir_a))
        t1_1_b = np.zeros((nocc_b, nvir_b))
    else:
        f_ov_a, f_ov_b = adc.f_ov
        t1_1_a = adc.t1[2][0][:]
        t1_1_b = adc.t1[2][1][:]

    if adc.t1[0][0] is not None:
        t1_2_a = adc.t1[0][0][:]
        t1_2_b = adc.t1[0][1][:]
    else:
        t1_2_a = np.zeros((nocc_a, nvir_a))
        t1_2_b = np.zeros((nocc_b, nvir_b))

    n_singles_a = nocc_a * nvir_a
    n_singles_b = nocc_b * nvir_b
    n_doubles_aaaa = nocc_a * (nocc_a - 1) * nvir_a * (nvir_a - 1) // 4
    n_doubles_ab = nocc_a * nocc_b * nvir_a * nvir_b
    n_doubles_bbbb = nocc_b * (nocc_b - 1) * nvir_b * (nvir_b - 1) // 4

    ij_ind_a = np.tril_indices(nocc_a, k=-1)
    ij_ind_b = np.tril_indices(nocc_b, k=-1)
    ab_ind_a = np.tril_indices(nvir_a, k=-1)
    ab_ind_b = np.tril_indices(nvir_b, k=-1)

    s_aa = 0
    f_aa = n_singles_a
    s_bb = f_aa
    f_bb = s_bb + n_singles_b
    s_aaaa = f_bb
    f_aaaa = s_aaaa + n_doubles_aaaa
    s_ab = f_aaaa
    f_ab = s_ab + n_doubles_ab
    s_bbbb = f_ab
    f_bbbb = s_bbbb + n_doubles_bbbb

    rdm1_a  = np.zeros((nmo_a,nmo_a))
    rdm1_b  = np.zeros((nmo_b,nmo_b))

    L_aa = L[s_aa:f_aa].reshape(nocc_a, nvir_a)
    L_bb = L[s_bb:f_bb].reshape(nocc_b, nvir_b)
    L_aaaa = L[s_aaaa:f_aaaa].reshape(int((nocc_a * (nocc_a - 1)) / 2), int((nvir_a * (nvir_a - 1)) / 2))
    L_ab = L[s_ab:f_ab].reshape(nocc_a, nocc_b, nvir_a, nvir_b)
    L_bbbb = L[s_bbbb:f_bbbb].reshape(int((nocc_b * (nocc_b - 1)) / 2), int((nvir_b * (nvir_b - 1)) / 2))

    R_aa = R[s_aa:f_aa].reshape(nocc_a, nvir_a)
    R_bb = R[s_bb:f_bb].reshape(nocc_b, nvir_b)
    R_aaaa = R[s_aaaa:f_aaaa].reshape(int((nocc_a * (nocc_a - 1)) / 2), int((nvir_a * (nvir_a - 1)) / 2))
    R_ab = R[s_ab:f_ab].reshape(nocc_a, nocc_b, nvir_a, nvir_b)
    R_bbbb = R[s_bbbb:f_bbbb].reshape(int((nocc_b * (nocc_b - 1)) / 2), int((nvir_b * (nvir_b - 1)) / 2))

    L_vv_u_a = np.zeros((int((nocc_a * (nocc_a - 1)) / 2), nvir_a, nvir_a))
    L_vv_u_a[:,ab_ind_a[0],ab_ind_a[1]] = L_aaaa
    L_vv_u_a[:,ab_ind_a[1],ab_ind_a[0]] = -L_aaaa
    L_aaaa_u = np.zeros((nocc_a, nocc_a, nvir_a, nvir_a))
    L_aaaa_u[ij_ind_a[0],ij_ind_a[1],:,:] = L_vv_u_a
    L_aaaa_u[ij_ind_a[1],ij_ind_a[0],:,:]= -L_vv_u_a

    L_vv_u_b = np.zeros((int((nocc_b * (nocc_b - 1)) / 2), nvir_b, nvir_b))
    L_vv_u_b[:,ab_ind_b[0],ab_ind_b[1]] = L_bbbb
    L_vv_u_b[:,ab_ind_b[1],ab_ind_b[0]] = -L_bbbb
    L_bbbb_u = np.zeros((nocc_b, nocc_b, nvir_b, nvir_b))
    L_bbbb_u[ij_ind_b[0],ij_ind_b[1],:,:]= L_vv_u_b
    L_bbbb_u[ij_ind_b[1],ij_ind_b[0],:,:]= -L_vv_u_b

    R_vv_u_a = np.zeros((int((nocc_a * (nocc_a - 1)) / 2), nvir_a, nvir_a))
    R_vv_u_a[:,ab_ind_a[0],ab_ind_a[1]] = R_aaaa
    R_vv_u_a[:,ab_ind_a[1],ab_ind_a[0]] = -R_aaaa
    R_aaaa_u = np.zeros((nocc_a, nocc_a, nvir_a, nvir_a))
    R_aaaa_u[ij_ind_a[0],ij_ind_a[1],:,:] = R_vv_u_a
    R_aaaa_u[ij_ind_a[1],ij_ind_a[0],:,:]= -R_vv_u_a

    R_vv_u_b = np.zeros((int((nocc_b * (nocc_b - 1)) / 2), nvir_b, nvir_b))
    R_vv_u_b[:,ab_ind_b[0],ab_ind_b[1]] = R_bbbb
    R_vv_u_b[:,ab_ind_b[1],ab_ind_b[0]] = -R_bbbb
    R_bbbb_u = np.zeros((nocc_b, nocc_b, nvir_b, nvir_b))
    R_bbbb_u[ij_ind_b[0],ij_ind_b[1],:,:]= R_vv_u_b
    R_bbbb_u[ij_ind_b[1],ij_ind_b[0],:,:]= -R_vv_u_b

######### block- ij
    rdm1_a[:nocc_a, :nocc_a] =- np.einsum('Ja,Ia->IJ', L_aa, R_aa, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('ia,ia->', L_aa, R_aa, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('ia,ia->', L_bb, R_bb, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] =- np.einsum('Ja,Ia->IJ', L_bb, R_bb, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('ia,ia->', L_aa, R_aa, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('ia,ia->', L_bb, R_bb, optimize = True)

    rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,ib,Ib->IJ', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,ib,Jb->IJ', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ib,Jb->IJ', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ia,Jb->IJ', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ib,Jb->IJ', L_bb, R_bb, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('Ja,ia,ijbc,Ijbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('ia,Ia,ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,ja,Iibc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Iiac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,ijbc,Ijbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,jicb->IJ', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Iiac,Jjcb->IJ', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,jica->IJ', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Jjbc,Iica->IJ', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijca,Jjcb->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ja,Iibc,Jjbc->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Iica,Jjcb->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Ib,Jb->IJ', L_aa, R_aa, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,ib,Ib->IJ', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,ib,Jb->IJ', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Ib,Jb->IJ', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Ia,Jb->IJ', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jIbc,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jIac,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ja,iIbc,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,iIac,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,jJcb->IJ', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,iIac,Jjbc->IJ', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,ijbc,jIca->IJ', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,jJbc,Iiac->IJ', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,jibc,jIbc->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,jIca,jicb->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,jibc,jJbc->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,jica,jJcb->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jIbc,jJbc->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jIca,jJcb->IJ', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('Ja,ia,ijbc,Ijbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('ia,Ia,ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,ja,Iibc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,Iiac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)

    rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,Iiab,Jb->IJ', L_aa, R_aaaa_u, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] += np.einsum('Jiab,ia,Ib->IJ', L_aaaa_u, R_aa, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('Jiab,ib,Ia->IJ', L_ab, R_bb, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,Iiba,Jb->IJ', L_bb, R_ab, t1_1_a, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,iIab,Jb->IJ', L_aa, R_ab, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('iJab,ia,Ib->IJ', L_ab, R_aa, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,Iiab,Jb->IJ', L_bb, R_bbbb_u, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] += np.einsum('Jiab,ia,Ib->IJ', L_bbbb_u, R_bb, t1_1_b, optimize = True)

    rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jiab,Iiab->IJ', L_aaaa_u, R_aaaa_u, optimize = True)
    rdm1_a[:nocc_a, :nocc_a] -= np.einsum('Jiab,Iiab->IJ', L_ab, R_ab, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += 1/4 * np.einsum('ijab,ijab->', L_aaaa_u, R_aaaa_u, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += np.einsum('ijab,ijab->', L_ab, R_ab, optimize = True)
    rdm1_a[occ_list_a, occ_list_a] += 1/4 * np.einsum('ijab,ijab->', L_bbbb_u, R_bbbb_u, optimize = True)

    rdm1_b[:nocc_b, :nocc_b] -= np.einsum('iJab,iIab->IJ', L_ab, R_ab, optimize = True)
    rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Jiab,Iiab->IJ', L_bbbb_u, R_bbbb_u, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += 1/4 * np.einsum('ijab,ijab->', L_aaaa_u, R_aaaa_u, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += np.einsum('ijab,ijab->', L_ab, R_ab, optimize = True)
    rdm1_b[occ_list_b, occ_list_b] += 1/4 * np.einsum('ijab,ijab->', L_bbbb_u, R_bbbb_u, optimize = True)

########## block- ab
    rdm1_a[nocc_a:, nocc_a:]  = np.einsum('iA,iB->AB', L_aa, R_aa, optimize = True)

    rdm1_b[nocc_b:, nocc_b:]  = np.einsum('iA,iB->AB', L_bb, R_bb, optimize = True)

    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,ja,jB->AB', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,ja,jA->AB', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jA,jB->AB', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,iB,jA->AB', L_aa, R_aa, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jA,jB->AB', L_bb, R_bb, t1_1_a, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('iA,ia,jkab,jkBb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('ia,iB,jkab,jkAb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ib,jkBa,jkAb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,ikBa,jkAb->AB', L_aa, R_aa, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,jkab,jkBb->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,jkab,jkAb->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,kjba->AB', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,ikBa,kjAb->AB', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,kiba->AB', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,jkAb,kiBa->AB', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_a, t2_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ib,jkBa,jkAb->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,kiBb,kjAb->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,kiBa,kjAb->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)

    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jA,jB->AB', L_aa, R_aa, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,ja,jB->AB', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,ja,jA->AB', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jA,jB->AB', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,iB,jA->AB', L_bb, R_bb, t1_1_b, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbA,jkbB->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ib,jkaB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,ikbB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,ikaB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,kjbA->AB', L_aa, R_bb, t2_1_a, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,ikaB,jkAb->AB', L_aa, R_bb, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,jkab,kibB->AB', L_bb, R_aa, t2_1_a, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,jkbA,ikBa->AB', L_bb, R_aa, t2_1_ab, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,jkba,jkbB->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,kibB,kjba->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,jkba,jkbA->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbA,jkbB->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,kiba,kjbA->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,kibB,kjbA->AB', L_bb, R_bb, t2_1_ab, t2_1_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('iA,ia,jkab,jkBb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('ia,iB,jkab,jkAb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ib,jkBa,jkAb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,ikBa,jkAb->AB', L_bb, R_bb, t2_1_b, t2_1_b, optimize = True)

    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ijBa,jA->AB', L_aa, R_aaaa_u, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ijAa,ia,jB->AB', L_aaaa_u, R_aa, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ijAa,ja,iB->AB', L_ab, R_bb, t1_1_a, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jiBa,jA->AB', L_bb, R_ab, t1_1_a, optimize = True)

    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ijaB,jA->AB', L_aa, R_ab, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ijaA,ia,jB->AB', L_ab, R_aa, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ijBa,jA->AB', L_bb, R_bbbb_u, t1_1_b, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ijAa,ia,jB->AB', L_bbbb_u, R_bb, t1_1_b, optimize = True)

    rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ijAa,ijBa->AB', L_aaaa_u, R_aaaa_u, optimize = True)
    rdm1_a[nocc_a:, nocc_a:] += np.einsum('ijAa,ijBa->AB', L_ab, R_ab, optimize = True)

    rdm1_b[nocc_b:, nocc_b:] += np.einsum('ijaA,ijaB->AB', L_ab, R_ab, optimize = True)
    rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ijAa,ijBa->AB', L_bbbb_u, R_bbbb_u, optimize = True)

#######G^100#### block- ia
    rdm1_a[:nocc_a, nocc_a:] =- np.einsum('ia,Ia,iA->IA', L_aa, R_aa, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ia,iA,Ia->IA', L_aa, R_aa, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_1_a, optimize = True)

    rdm1_b[:nocc_b, nocc_b:]  = np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,Ia,iA->IA', L_bb, R_bb, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,iA,Ia->IA', L_bb, R_bb, t1_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_1_b, optimize = True)

    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_aa, R_aa, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ib,jb,jiAa->IA', L_bb, R_aa, t1_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jA,jb,Iiba->IA', L_bb, R_aa, t1_1_a, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_a, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ia,Ia,iA->IA', L_aa, R_aa, t1_2_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ia,iA,Ia->IA', L_aa, R_aa, t1_2_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_2_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_2_a, optimize = True)

    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_aa, R_aa, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,jIaA->IA', L_aa, R_aa, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,iIbA->IA', L_aa, R_aa, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ib,jb,ijaA->IA', L_aa, R_bb, t1_1_b, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jA,jb,iIab->IA', L_aa, R_bb, t1_1_b, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,jibA->IA', L_bb, R_bb, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,jIba->IA', L_bb, R_bb, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_bb, R_bb, t1_1_a, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_1_b, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_2_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,Ia,iA->IA', L_bb, R_bb, t1_2_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,iA,Ia->IA', L_bb, R_bb, t1_2_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_2_b, optimize = True)

    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,IiAa->IA', L_aa, R_aaaa_u, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,IiAa->IA', L_bb, R_ab, optimize = True)

    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,iIaA->IA', L_aa, R_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,IiAa->IA', L_bb, R_bbbb_u, optimize = True)

    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ijab,Ia,ijAb->IA', L_aaaa_u, R_aa, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ijab,iA,Ijab->IA', L_aaaa_u, R_aa, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_aaaa_u, R_aa, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,Ia,ijAb->IA', L_ab, R_aa, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,iA,Ijab->IA', L_ab, R_aa, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_ab, R_aa, t2_1_ab, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,jb,IiAa->IA', L_ab, R_bb, t2_1_a, optimize = True)
    rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_bbbb_u, R_bb, t2_1_ab, optimize = True)

    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,jIbA->IA', L_aaaa_u, R_aa, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,IjAb->IA', L_ab, R_aa, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,Ib,ijaA->IA', L_ab, R_bb, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,jA,iIab->IA', L_ab, R_bb, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,jb,iIaA->IA', L_ab, R_bb, t2_1_ab, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ijab,Ia,ijAb->IA', L_bbbb_u, R_bb, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ijab,iA,Ijab->IA', L_bbbb_u, R_bb, t2_1_b, optimize = True)
    rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,IjAb->IA', L_bbbb_u, R_bb, t2_1_b, optimize = True)

############ block- ai
    rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
    rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    ####### ADC(2)-x SPIN ADAPTED EXCITED STATE OPDM WITH SQA ################
    if adc.method == "adc(3)" or adc.method == "adc(2)-x":
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ijab,Iiab,jA->IA', L_aaaa_u, R_aaaa_u, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ijab,ijAa,Ib->IA', L_aaaa_u, R_aaaa_u, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ijab,ijab,IA->IA', L_aaaa_u, R_aaaa_u, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,Ijab,iA->IA', L_ab, R_ab, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,ijAb,Ia->IA', L_ab, R_ab, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ijab,IA->IA', L_ab, R_ab, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ijab,ijab,IA->IA', L_bbbb_u, R_bbbb_u, t1_1_a, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ijab,ijab,IA->IA', L_aaaa_u, R_aaaa_u, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,iIab,jA->IA', L_ab, R_ab, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,ijaA,Ib->IA', L_ab, R_ab, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ijab,IA->IA', L_ab, R_ab, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ijab,Iiab,jA->IA', L_bbbb_u, R_bbbb_u, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ijab,ijAa,Ib->IA', L_bbbb_u, R_bbbb_u, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ijab,ijab,IA->IA', L_bbbb_u, R_bbbb_u, t1_1_b, optimize = True)

        rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
        rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    ####### ADC(3) SPIN ADAPTED EXCITED STATE OPDM WITH SQA ################
    if adc.method == "adc(3)":
        ### Redundant Variables used for names from SQA
        t2_2_a = adc.t2[1][0][:]
        t2_2_ab = adc.t2[1][1][:]
        t2_2_b = adc.t2[1][2][:]
        if adc.t1[1][0] is not None:
            t1_3_a = adc.t1[1][0][:]
            t1_3_b = adc.t1[1][1][:]
        else:
            t1_3_a = np.zeros((nocc_a, nvir_a))
            t1_3_b = np.zeros((nocc_b, nvir_b))

        ###################################################

############# block- ij
        ### 030 ###
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,Ib,ib->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,ib,Ib->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,Jb,ib->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,ib,Jb->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ib,Jb->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Jb,Ib->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ia,Jb->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Jb,Ia->IJ', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('Ja,ia,Ijbc,ijbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('Ja,ia,ijbc,Ijbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('ia,Ia,Jjbc,ijbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('ia,Ia,ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Jjbc,Ijac->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,ja,Iibc,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,ja,Jjbc,Iibc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Iiac,Jjbc->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Jjbc,Iiac->IJ', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,Ijbc,ijbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ia,ijbc,Ijbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,Jjbc,ijbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ia,ijbc,Jjbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Jjbc,Ijac->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,jicb->IJ', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Iiac,Jjcb->IJ', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,jicb,Ijac->IJ', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Jjcb,Iiac->IJ', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,jica->IJ', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Jjbc,Iica->IJ', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,jica,Jjbc->IJ', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jb,Iica,Jjbc->IJ', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ib,Jb->IJ', L_bb, R_bb, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Jb,Ib->IJ', L_bb, R_bb, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_bb, R_bb, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Ijca,Jjcb->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ib,Jjcb,Ijca->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ja,Iibc,Jjbc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ja,Jjbc,Iibc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Iica,Jjcb->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,jb,Jjcb,Iica->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('Ja,ia,Ib,jc,ijbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('Ja,ia,ib,jc,Ijbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('ia,Ia,Jb,jc,ijbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('ia,Ia,ib,jc,Jjbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ia,Ib,jc,Jjbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ia,Jb,jc,Ijbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Ia,jc,Jjbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Jb,jc,Ijac->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('Ja,ia,Ijbc,ib,jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/6 * \
            np.einsum('Ja,ia,ijbc,jb,Ic->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('Ja,ib,Ijac,ic,jb->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('Ja,ib,ijbc,ja,Ic->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('ia,Ia,Jjbc,ib,jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/6 * \
            np.einsum('ia,Ia,ijbc,jb,Jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('ia,Ib,Jjbc,ic,ja->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('ia,Ib,ijac,jb,Jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ia,Ijbc,jb,Jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ia,Jjbc,jb,Ic->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Ijac,Jb,jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ib,Ijac,jb,Jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Jjbc,Ia,jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ib,Jjbc,ja,Ic->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ja,Iibc,jb,Jc->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ja,Jjbc,ib,Ic->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,jb,Iiac,jc,Jb->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,jb,Jjbc,ic,Ia->IJ', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('Ja,ib,jicb,ja,Ic->IJ', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,jb,Jjcb,ic,Ia->IJ', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('Ja,ib,Ijac,ic,jb->IJ', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/6 * \
            np.einsum('ia,Ib,jica,jb,Jc->IJ', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,jb,Iica,jc,Jb->IJ', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/3 * \
            np.einsum('ia,Ib,Jjbc,ic,ja->IJ', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ia,Ib,jc,Jjbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * \
            np.einsum('ia,ia,Jb,jc,Ijbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Ic,ja,Jjcb->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ib,Jc,jb,Ijca->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ja,Ib,ic,Jjbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ja,Jb,jc,Iibc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ia,Ijbc,jb,Jc->IJ', L_bb, R_bb, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * \
            np.einsum('ia,ia,Jjbc,jb,Ic->IJ', L_bb, R_bb, t2_1_a, t1_1_a, t1_1_a, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Ib,Jb->IJ', L_aa, R_aa, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Jb,Ib->IJ', L_aa, R_aa, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jIbc,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jJbc,jIbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jIac,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jJbc,jIac->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ja,iIbc,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ja,jJbc,iIbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,iIac,jJbc->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,jJbc,iIac->IJ', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_aa, R_aa, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_aa, R_aa, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,jJcb->IJ', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,jJcb,ijac->IJ', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,iIac,Jjbc->IJ', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,Jjbc,iIac->IJ', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,ijbc,jIca->IJ', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,jIca,ijbc->IJ', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,jJbc,Iiac->IJ', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jb,Iiac,jJbc->IJ', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,Ib,ib->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,ib,Ib->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,Jb,ib->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,ib,Jb->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Ib,Jb->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,Jb,Ib->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Ia,Jb->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Jb,Ia->IJ', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,jIbc,jibc->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ia,jibc,jIbc->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,jIca,jicb->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,jicb,jIca->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,jJbc,jibc->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Ia,jibc,jJbc->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,jJcb,jica->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,jica,jJcb->IJ',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jIbc,jJbc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ia,jJbc,jIbc->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jIca,jJcb->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,jJcb,jIca->IJ', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('Ja,ia,Ijbc,ijbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('Ja,ia,ijbc,Ijbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,Ijac,ijbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Ja,ib,ijbc,Ijac->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('ia,Ia,Jjbc,ijbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('ia,Ia,ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,Jjbc,ijac->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ib,ijac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Ijbc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,ia,Jjbc,Ijbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Ijac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ib,Jjbc,Ijac->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,ja,Iibc,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,ja,Jjbc,Iibc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,Iiac,Jjbc->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jb,Jjbc,Iiac->IJ', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ia,jb,Ic,jJbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ia,jb,Jc,jIbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,ja,Ic,jJbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,jb,Jc,jIac->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ja,ib,Ic,jJbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ja,jb,Jc,iIbc->IJ', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ia,Ijbc,jb,Jc->IJ', L_aa, R_aa, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ia,Jjbc,jb,Ic->IJ', L_aa, R_aa, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('ia,Ib,jJcb,ic,ja->IJ', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('ia,Ib,ijac,jb,Jc->IJ', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,jb,iIac,jc,Jb->IJ', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('Ja,ib,jIca,ic,jb->IJ', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('Ja,ib,ijbc,ja,Ic->IJ', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,jb,jJbc,ic,Ia->IJ', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('Ja,ia,jb,Ic,jibc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('Ja,ia,jb,ic,jIbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('ia,Ia,jb,Jc,jibc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('ia,Ia,jb,ic,jJbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ia,jb,Ic,jJbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ia,jb,Jc,jIbc->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,jc,Ia,jJcb->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,jc,Jb,jIca->IJ', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('Ja,ia,Ijbc,ib,jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/6 * \
            np.einsum('Ja,ia,ijbc,jb,Ic->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('Ja,ib,Ijac,ic,jb->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('Ja,ib,ijbc,ja,Ic->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('ia,Ia,Jjbc,ib,jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/6 * \
            np.einsum('ia,Ia,ijbc,jb,Jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/3 * \
            np.einsum('ia,Ib,Jjbc,ic,ja->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/6 * \
            np.einsum('ia,Ib,ijac,jb,Jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ia,Ijbc,jb,Jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ia,Jjbc,jb,Ic->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,Ijac,Jb,jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ib,Ijac,jb,Jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * \
            np.einsum('ia,ib,Jjbc,Ia,jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ib,Jjbc,ja,Ic->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ja,Iibc,jb,Jc->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,ja,Jjbc,ib,Ic->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,jb,Iiac,jc,Jb->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * \
            np.einsum('ia,jb,Jjbc,ic,Ia->IJ', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,Iiab,Jb->IJ', L_aa, R_aaaa_u, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('Jiab,ia,Ib->IJ', L_aaaa_u, R_aa, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('Jiab,ib,Ia->IJ', L_ab, R_bb, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,Iiba,Jb->IJ', L_bb, R_ab, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/4 * np.einsum('Ja,ijab,Ic,ijbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Iiab,jc,Jjbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('ia,Iibc,ja,Jjbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Ijab,ic,Jjbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ijab,Ic,Jjbc->IJ', L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,ijbc,Ia,Jjbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Iiab,jc,Jjbc->IJ',
                                                    L_aa, R_aaaa_u, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Ja,ijab,Ic,ijcb->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ijab,ic,Jjcb->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ijab,Ic,Jjcb->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,ijbc,Ia,Jjbc->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jiab,ia,jc,Ijbc->IJ',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/4 * np.einsum('Jiab,ic,jc,Ijab->IJ',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jiab,ja,jc,Iibc->IJ',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/4 * np.einsum('ijab,Ia,Jc,ijbc->IJ',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ijab,ia,Jc,Ijbc->IJ', L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ijab,ic,Jc,Ijab->IJ',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jiab,ia,jc,Ijbc->IJ',
                                                    L_aaaa_u, R_aa, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jiab,ja,jc,Iicb->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ijab,Ia,Jc,ijcb->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ijab,ia,Jc,Ijcb->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ijab,ic,Jc,Ijab->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jiab,ib,jc,Ijac->IJ', L_ab, R_bb, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ijab,jb,Jc,Iiac->IJ', L_ab, R_bb, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('Jiab,ib,jc,Ijac->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jiab,ic,jc,Ijab->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('Jiab,jb,jc,Iiac->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Iiba,jc,Jjbc->IJ', L_bb, R_ab, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += np.einsum('ia,jiba,Ic,Jjbc->IJ', L_bb, R_ab, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= 1/2 * np.einsum('ia,Iiba,jc,Jjbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Iibc,ja,Jjbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += 1/2 * np.einsum('ia,Ijba,ic,Jjbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ia,ijab,Ic,Jjcb->IJ', L_bb, R_bbbb_u, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] -= np.einsum('ijab,ia,Jc,Ijcb->IJ', L_bbbb_u, R_bb, t1_1_a, t2_1_ab, optimize = True)

        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,iIab,Jb->IJ', L_aa, R_ab, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('iJab,ia,Ib->IJ', L_ab, R_aa, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,Iiab,Jb->IJ', L_bb, R_bbbb_u, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('Jiab,ia,Ib->IJ', L_bbbb_u, R_bb, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,ijab,Ic,jJbc->IJ', L_aa, R_aaaa_u, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,iIab,jc,jJcb->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,iIbc,ja,jJbc->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,jIab,ic,jJcb->IJ', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,iIab,jc,Jjbc->IJ', L_aa, R_ab, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ijab,Ic,Jjbc->IJ', L_aa, R_ab, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ijab,ia,Jc,jIbc->IJ', L_aaaa_u, R_aa, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('iJab,ia,jc,jIcb->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('iJab,ic,jc,jIab->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('iJab,ja,jc,iIcb->IJ', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('iJab,ia,jc,Ijbc->IJ', L_ab, R_aa, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ijab,ia,Jc,Ijbc->IJ', L_ab, R_aa, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('iJab,jb,jc,iIac->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ijab,Ib,Jc,ijac->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ijab,jb,Jc,iIac->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ijab,jc,Jc,iIab->IJ', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Ja,ijba,Ic,ijbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,jIba,ic,jJbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= np.einsum('ia,jiba,Ic,jJbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,jibc,Ia,jJbc->IJ', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Iiab,jc,jJcb->IJ',
                                                    L_bb, R_bbbb_u, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/4 * np.einsum('Ja,ijab,Ic,ijbc->IJ',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,Iiab,jc,Jjbc->IJ',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('ia,Iibc,ja,Jjbc->IJ',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('ia,Ijab,ic,Jjbc->IJ',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ia,ijab,Ic,Jjbc->IJ', L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ia,ijbc,Ia,Jjbc->IJ',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Jiab,ia,jc,jIcb->IJ',
                                                    L_bbbb_u, R_bb, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('Jiab,ia,jc,Ijbc->IJ',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/4 * np.einsum('Jiab,ic,jc,Ijab->IJ',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/2 * np.einsum('Jiab,ja,jc,Iibc->IJ',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] -= 1/4 * np.einsum('ijab,Ia,Jc,ijbc->IJ',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += np.einsum('ijab,ia,Jc,Ijbc->IJ', L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += 1/2 * np.einsum('ijab,ic,Jc,Ijab->IJ',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#

############# block- ab
        ### 030 ###
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,jB,ja->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,ja,jB->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,jA,ja->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,ja,jA->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jA,jB->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jB,jA->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,iB,jA->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,jA,iB->AB', L_aa, R_aa, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('iA,ia,jkBb,jkab->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('iA,ia,jkab,jkBb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('ia,iB,jkAb,jkab->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('ia,iB,jkab,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkBb,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ib,jkAb,jkBa->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ib,jkBa,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,jkAb,ikBb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,ikBa,jkAb->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,jkAb,ikBa->AB', L_aa, R_aa, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,jkBb,jkab->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ia,jkab,jkBb->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,jkAb,jkab->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,iB,jkab,jkAb->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkBb,jkAb->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB',
                                                    L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,jkAb,ikBb->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,kjba->AB', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,ikBa,kjAb->AB', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,kjba,ikBb->AB', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,kjAb,ikBa->AB', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,kiba->AB', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,jkAb,kiBa->AB', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,kiba,jkAb->AB', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jb,kiBa,jkAb->AB', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jA,jB->AB', L_bb, R_bb, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jB,jA->AB', L_bb, R_bb, t1_1_a, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ia,jkBb,jkAb->AB', L_bb, R_bb, t2_1_a, t2_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ia,jkBb,jkAb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ib,jkAb,jkBa->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ib,jkBa,jkAb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,kiBb,kjAb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ja,kjAb,kiBb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,kiBa,kjAb->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jb,kjAb,kiBa->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('iA,ia,jB,kb,jkab->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('iA,ia,ja,kb,jkBb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('ia,iB,jA,kb,jkab->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('ia,iB,ja,kb,jkAb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jA,kb,jkBb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jB,kb,jkAb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,iB,kb,jkAb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,jA,kb,ikBb->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('iA,ia,jkBb,ja,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('iA,ia,jkab,jB,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('iA,ja,ikBb,jb,ka->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('iA,ja,jkab,ib,kB->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('ia,iB,jkAb,ja,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('ia,iB,jkab,jA,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jkAb,jB,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jkBb,jA,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ib,jkAb,ja,kB->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ib,jkBa,jb,kA->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('ia,jB,ikab,jb,kA->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('ia,jB,jkAb,ib,ka->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,ikBb,jA,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ja,ikBb,jb,kA->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,jkAb,iB,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ja,jkAb,ib,kB->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,jb,ikBa,jA,kb->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,jb,jkAb,iB,ka->AB', L_aa, R_aa, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('iA,ja,kjba,ib,kB->AB', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,kjAb,iB,ka->AB', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('iA,ja,ikBb,jb,ka->AB', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/6 * \
            np.einsum('ia,jB,kiba,jb,kA->AB', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,kiBa,jA,kb->AB', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/3 * \
            np.einsum('ia,jB,jkAb,ib,ka->AB', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jA,kb,jkBb->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jB,kb,jkAb->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ib,jA,kb,jkBa->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ib,jB,ka,jkAb->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,kA,jb,kiBb->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * \
            np.einsum('ia,ja,kB,ib,kjAb->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jkAb,jB,kb->AB', L_bb, R_bb, t2_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * \
            np.einsum('ia,ia,jkBb,jA,kb->AB', L_bb, R_bb, t2_1_a, t1_1_a, t1_1_a, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jA,jB->AB', L_aa, R_aa, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jB,jA->AB', L_aa, R_aa, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbA,jkbB->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ib,jkaB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ib,jkbA,jkaB->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,ikbB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,jkbA,ikbB->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,ikaB,jkbA->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,jkbA,ikaB->AB', L_aa, R_aa, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_aa, R_aa, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkBb,jkAb->AB', L_aa, R_aa, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,kjbA->AB', L_aa, R_bb, t2_1_a, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,kjbA,ikab->AB', L_aa, R_bb, t2_1_ab, t2_2_a, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,ikaB,jkAb->AB', L_aa, R_bb, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,jkAb,ikaB->AB', L_aa, R_bb, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,jkab,kibB->AB', L_bb, R_aa, t2_1_a, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,kibB,jkab->AB', L_bb, R_aa, t2_1_ab, t2_2_a, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,jkbA,ikBa->AB', L_bb, R_aa, t2_1_ab, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jb,ikBa,jkbA->AB', L_bb, R_aa, t2_1_b, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,jB,ja->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,ja,jB->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,jA,ja->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,ja,jA->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jA,jB->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jB,jA->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,iB,jA->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,jA,iB->AB', L_bb, R_bb, t1_1_b, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,jkbB,jkba->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,ia,jkba,jkbB->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,kibB,kjba->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,kjba,kibB->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,jkbA,jkba->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,iB,jkba,jkbA->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbA,jkbB->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ia,jkbB,jkbA->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,kiba,kjbA->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,kjbA,kiba->AB',
                                                    L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,kibB,kjbA->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,kjbA,kibB->AB', L_bb, R_bb, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('iA,ia,jkBb,jkab->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('iA,ia,jkab,jkBb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,ikBb,jkab->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('iA,ja,jkab,ikBb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('ia,iB,jkAb,jkab->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('ia,iB,jkab,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkAb,jkBb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ia,jkBb,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ib,jkAb,jkBa->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ib,jkBa,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,ikab,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,jB,jkAb,ikab->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,ikBb,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ja,jkAb,ikBb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,ikBa,jkAb->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jb,jkAb,ikBa->AB', L_bb, R_bb, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jb,kA,jkbB->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jb,kB,jkbA->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ib,ja,kB,jkbA->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ib,jb,kA,jkaB->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,ib,kB,jkbA->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,jb,kA,ikbB->AB', L_aa, R_aa, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jkAb,jB,kb->AB', L_aa, R_aa, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jkBb,jA,kb->AB', L_aa, R_aa, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('ia,jB,kjbA,ib,ka->AB', L_aa, R_bb, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('ia,jB,ikab,jb,kA->AB', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,ikaB,jA,kb->AB', L_aa, R_bb, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('iA,ja,kibB,jb,ka->AB', L_bb, R_aa, t2_1_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('iA,ja,jkab,ib,kB->AB', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,jkbA,iB,ka->AB', L_bb, R_aa, t2_1_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('iA,ia,jb,kB,jkba->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('iA,ia,jb,ka,jkbB->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('ia,iB,jb,kA,jkba->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('ia,iB,jb,ka,jkbA->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jb,kA,jkbB->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jb,kB,jkbA->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,kb,iB,kjbA->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,kb,jA,kibB->AB', L_bb, R_bb, t1_1_a, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('iA,ia,jkBb,ja,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('iA,ia,jkab,jB,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('iA,ja,ikBb,jb,ka->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('iA,ja,jkab,ib,kB->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('ia,iB,jkAb,ja,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('ia,iB,jkab,jA,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jkAb,jB,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ia,jkBb,jA,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ib,jkAb,ja,kB->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ib,jkBa,jb,kA->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/6 * \
            np.einsum('ia,jB,ikab,jb,kA->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/3 * \
            np.einsum('ia,jB,jkAb,ib,ka->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,ikBb,jA,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ja,ikBb,jb,kA->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * \
            np.einsum('ia,ja,jkAb,iB,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,ja,jkAb,ib,kB->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,jb,ikBa,jA,kb->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * \
            np.einsum('ia,jb,jkAb,iB,ka->AB', L_bb, R_bb, t2_1_b, t1_1_b, t1_1_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ijBa,jA->AB', L_aa, R_aaaa_u, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ijAa,ia,jB->AB', L_aaaa_u, R_aa, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ijAa,ja,iB->AB', L_ab, R_bb, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,jiBa,jA->AB', L_bb, R_ab, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/4 * np.einsum('iA,ijab,kB,jkab->AB',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ijBa,kb,jkAb->AB',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,ijBb,ka,jkAb->AB',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,ijab,kB,jkAb->AB', L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('ia,jkBa,ib,jkAb->AB',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,jkab,iB,jkAb->AB',
                                                    L_aa, R_aaaa_u, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ijBa,kb,jkAb->AB',
                                                    L_aa, R_aaaa_u, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('iA,ijab,kB,kjab->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,ijBb,ka,kjAb->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ijab,kB,kjAb->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jkab,iB,jkAb->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijAa,ia,kb,jkBb->AB',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ijAa,ib,kb,jkBa->AB',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/4 * np.einsum('ijAa,ka,kb,ijBb->AB',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/4 * np.einsum('ijab,iB,kA,jkab->AB',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ijab,ia,kA,jkBb->AB', L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijab,ka,kA,ijBb->AB',
                                                    L_aaaa_u, R_aa, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijAa,ia,kb,jkBb->AB',
                                                    L_aaaa_u, R_aa, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijAa,ib,kb,kjBa->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijab,iB,kA,kjab->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ijab,ia,kA,kjBb->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ijab,ka,kA,ijBb->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ijAa,ja,kb,ikBb->AB', L_ab, R_bb, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ijab,jb,kA,ikBa->AB', L_ab, R_bb, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ijAa,ja,kb,ikBb->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijAa,jb,kb,ikBa->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ijAa,ka,kb,ijBb->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jiBa,kb,jkAb->AB', L_bb, R_ab, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= np.einsum('ia,jiba,kB,jkAb->AB', L_bb, R_ab, t1_1_a, t2_1_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += 1/2 * np.einsum('ia,jiBa,kb,jkAb->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,jiBb,ka,jkAb->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] -= 1/2 * np.einsum('ia,jkBa,ib,jkAb->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ia,ijab,kB,kjAb->AB', L_bb, R_bbbb_u, t1_1_a, t2_1_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += np.einsum('ijab,ia,kA,kjBb->AB', L_bbbb_u, R_bb, t1_1_a, t2_1_ab, optimize = True)

        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ijaB,jA->AB', L_aa, R_ab, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ijaA,ia,jB->AB', L_ab, R_aa, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ijBa,jA->AB', L_bb, R_bbbb_u, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ijAa,ia,jB->AB', L_bbbb_u, R_bb, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,ijab,kB,jkbA->AB', L_aa, R_aaaa_u, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ijaB,kb,kjbA->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ijbB,ka,kjbA->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,jkaB,ib,jkbA->AB', L_aa, R_ab, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ijaB,kb,jkAb->AB', L_aa, R_ab, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ijab,kB,jkAb->AB', L_aa, R_ab, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ijab,ia,kA,jkbB->AB', L_aaaa_u, R_aa, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ijaA,ia,kb,kjbB->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijaA,ib,kb,kjaB->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijaA,ka,kb,ijbB->AB', L_ab, R_aa, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ijaA,ia,kb,jkBb->AB', L_ab, R_aa, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ijab,ia,kA,jkBb->AB', L_ab, R_aa, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijaA,jb,kb,ikaB->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijab,jB,kA,ikab->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ijab,jb,kA,ikaB->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ijab,kb,kA,ijaB->AB', L_ab, R_bb, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('iA,jiab,kB,jkab->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,jibB,ka,jkbA->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += np.einsum('ia,jiba,kB,jkbA->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,jkba,iB,jkbA->AB', L_bb, R_ab, t1_1_b, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ijBa,kb,kjbA->AB',
                                                    L_bb, R_bbbb_u, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/4 * np.einsum('iA,ijab,kB,jkab->AB',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,ijBa,kb,jkAb->AB',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ia,ijBb,ka,jkAb->AB',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ia,ijab,kB,jkAb->AB', L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('ia,jkBa,ib,jkAb->AB',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ia,jkab,iB,jkAb->AB',
                                                    L_bb, R_bbbb_u, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijAa,ia,kb,kjbB->AB',
                                                    L_bbbb_u, R_bb, t1_1_a, t2_1_ab, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijAa,ia,kb,jkBb->AB',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/2 * np.einsum('ijAa,ib,kb,jkBa->AB',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/4 * np.einsum('ijAa,ka,kb,ijBb->AB',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += 1/4 * np.einsum('ijab,iB,kA,jkab->AB',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= np.einsum('ijab,ia,kA,jkBb->AB', L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] -= 1/2 * np.einsum('ijab,ka,kA,ijBb->AB',
                                                    L_bbbb_u, R_bb, t1_1_b, t2_1_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#
############# block- ia
        ### 030 ###
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ia,Ia,iA->IA', L_aa, R_aa, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ia,iA,Ia->IA', L_aa, R_aa, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_3_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_aa, R_aa, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_aa, R_aa, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_aa, R_aa, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_aa, R_aa, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ib,jb,jiAa->IA', L_bb, R_aa, t1_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jA,jb,Iiba->IA', L_bb, R_aa, t1_1_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ib,jb,jiAa->IA', L_bb, R_aa, t1_2_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jA,jb,Iiba->IA', L_bb, R_aa, t1_2_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_1_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ia,ib,jA,jb->IA', L_aa, R_aa, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,iA,ja,Ib,jb->IA', L_aa, R_aa, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jA,jb->IA', L_aa, R_aa, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * \
            np.einsum('ia,ib,Ia,jb,jA->IA', L_aa, R_aa, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * \
            np.einsum('ia,ja,iA,jb,Ib->IA', L_aa, R_aa, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,Ia,ib,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,Ia,jA,ikbc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ia,jb,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,Ib,ic,jkAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jA,ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,ja,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jc,ikAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,iA,Ib,jkac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,iA,ja,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,iA,jb,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * \
            np.einsum('ia,ib,Ia,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ib,Ic,jkAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ib,jA,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,ja,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ib,jc,IkAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,Ib,ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,ib,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/12 * \
            np.einsum('ia,jA,ka,Iibc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,kb,Iiac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ja,Ib,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * \
            np.einsum('ia,ja,iA,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,ib,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ja,kA,Iibc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ja,kb,IiAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,Ia,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,jb,Ic,ikAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,iA,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ic,IkAa,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,jb,kA,Iiac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ka,IiAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ia,ib,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ia,jA,ikbc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ia,jb,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jA,ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,ja,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,iA,Ib,jkac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,iA,ja,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,iA,jb,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * \
            np.einsum('ia,ib,Ia,jkbc,jkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ib,jA,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,ja,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,Ib,ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,ib,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ja,Ib,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * \
            np.einsum('ia,ja,iA,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,ib,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,Ia,ikAc,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,iA,Ikac,jkbc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ia,jb,ikAc,kjcb->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,jc,ikAa,kjbc->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,iA,jb,Ikac,kjcb->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,IkAc,kjcb->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,jc,IkAa,kjbc->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,kb,Iiac,jkcb->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,kb,IiAc,jkcb->IA', L_aa, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ia,jb,ikAc,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,iA,jb,Ikac,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,IkAc,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,Ia,ikAc,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,jb,Ic,ikAa,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,iA,Ikac,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ic,IkAa,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,jb,kA,Iiac,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ka,IiAc,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,Ia,ikAc,jkbc->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * \
            np.einsum('ia,jb,iA,Ikac,jkbc->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jA,jkbc,kica->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,jc,jkbc,kiAa->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,Ib,jkbc,kica->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,kb,jkbc,Iica->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,jb,Ic,jkbc,kiAa->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,jb,kA,jkbc,Iica->IA', L_bb, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jA,jkbc,ikac->IA', L_bb, R_aa, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,Ib,jkbc,ikac->IA', L_bb, R_aa, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,ic,jkAa,jkbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,Ib,ja,kiAc,kjbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,Ib,jc,kiAa,kjbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,ib,Ikca,jkcb->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,jA,ka,Iibc,jkbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jA,kb,Iica,jkcb->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ic,IkAa,jkbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ka,IiAc,jkbc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jA,jb->IA', L_bb, R_bb, t1_1_a, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ib,Ic,jkAa,jkcb->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ib,jA,Ikca,jkcb->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,jc,IkAa,jkcb->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ja,Ib,kiAc,kjbc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 2/3 * \
            np.einsum('ia,ja,kA,Iibc,kjbc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,kb,IiAc,kjbc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,jb,Ic,kiAa,kjcb->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 2/3 * \
            np.einsum('ia,jb,kA,Iica,kjcb->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,IkAc,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,ja,IkAc,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,ib,IkAc,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ia,jb,IkAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ib,ja,IkAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ib,jc,IkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,ja,ib,IkAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/6 * \
            np.einsum('ia,ja,kb,IiAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ic,IkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/6 * \
            np.einsum('ia,jb,ka,IiAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,ia,IA->IA', L_aa, R_aa, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,Ia,iA->IA', L_bb, R_bb, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ia,iA,Ia->IA', L_bb, R_bb, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ia,ia,IA->IA', L_bb, R_bb, t1_3_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_aa, R_aa, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,jIaA->IA', L_aa, R_aa, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,iIbA->IA', L_aa, R_aa, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_aa, R_aa, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,jIaA->IA', L_aa, R_aa, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,iIbA->IA', L_aa, R_aa, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_aa, R_aa, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ib,jb,ijaA->IA', L_aa, R_bb, t1_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jA,jb,iIab->IA', L_aa, R_bb, t1_1_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ib,jb,ijaA->IA', L_aa, R_bb, t1_2_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jA,jb,iIab->IA', L_aa, R_bb, t1_2_b, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,jibA->IA', L_bb, R_bb, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,jIba->IA', L_bb, R_bb, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_bb, R_bb, t1_1_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,jibA->IA', L_bb, R_bb, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,jIba->IA', L_bb, R_bb, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,jIbA->IA', L_bb, R_bb, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ia,jb,ijAb->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,Ib,jb,ijAa->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iA,jb,Ijab->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ia,jb,IjAb->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ib,jb,IjAa->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jA,jb,Iiab->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ja,jb,IiAb->IA', L_bb, R_bb, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,kIcA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,ja,jkbc,kIcA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ib,jc,jkbc,kIaA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,ib,jkbc,kIcA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ja,kb,jkbc,iIcA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ic,jkbc,kIaA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ka,jkbc,iIcA->IA', L_aa, R_aa, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,ja,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,ib,jkbc,IkAc->IA', L_aa, R_aa, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jA,jb->IA', L_aa, R_aa, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jkcb,jkcA->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,jA,kjbc,kIbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,kjcb,kIcA->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ib,Ic,jkaA,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ib,jA,kIac,kjbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,jc,kIaA,kjbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ja,Ib,ikcA,jkcb->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ja,kA,iIbc,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,kb,iIcA,jkcb->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,jb,Ic,ikaA,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,jb,kA,iIac,jkbc->IA', L_aa, R_aa, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_aa, R_aa, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_aa, R_aa, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_aa, R_aa, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,ic,jkaA,jkcb->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,ja,ikcA,jkcb->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jc,ikaA,jkcb->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,ib,kIac,kjbc->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,ka,iIbc,kjbc->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,kb,iIac,kjbc->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ic,kIaA,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ka,iIcA,kjcb->IA', L_aa, R_bb, t1_1_a, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jA,ikac,kjcb->IA', L_aa, R_bb, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,Ib,ikac,kjcb->IA', L_aa, R_bb, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jA,ikac,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,jc,ikaA,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,Ib,ikac,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,kb,iIac,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,jb,Ic,ikaA,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,jb,kA,iIac,jkbc->IA', L_aa, R_bb, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,Ia,jkbc,kicA->IA', L_bb, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,iA,jkbc,kIca->IA', L_bb, R_aa, t1_1_b, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,Ia,jkbc,ikAc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,jb,Ic,jkbc,ikAa->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,iA,jkbc,Ikac->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ic,jkbc,IkAa->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,jb,kA,jkbc,Iiac->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ka,jkbc,IiAc->IA', L_bb, R_aa, t1_1_b, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ia,jb,jkbc,kicA->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,iA,jb,jkbc,kIca->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,kIcA->IA', L_bb, R_bb, t1_1_a, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ia,jb,jkbc,ikAc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,jc,jkcb,ikAa->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,iA,jb,jkbc,Ikac->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,jc,jkcb,IkAa->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,kb,kjbc,Iiac->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,kb,kjbc,IiAc->IA', L_bb, R_bb, t1_1_a, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ia,ib,jA,jb->IA', L_bb, R_bb, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,iA,ja,Ib,jb->IA', L_bb, R_bb, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jA,jb->IA', L_bb, R_bb, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * \
            np.einsum('ia,ib,Ia,jb,jA->IA', L_bb, R_bb, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * \
            np.einsum('ia,ja,iA,jb,Ib->IA', L_bb, R_bb, t1_1_b, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ia,ib,jkcb,jkcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ia,jA,kibc,kjbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ia,jb,kicA,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jA,kica,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,ja,kicA,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,iA,Ib,jkca,jkcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,iA,ja,kjbc,kIbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,iA,jb,kIca,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,Ib,jkcb,jkcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 2/3 * \
            np.einsum('ia,ia,jA,kjbc,kIbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,kjcb,kIcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * \
            np.einsum('ia,ib,Ia,jkcb,jkcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ib,jA,kIca,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,ja,kjcb,kIcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,Ib,kica,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,ib,kIca,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ja,Ib,kicA,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * \
            np.einsum('ia,ja,iA,kjbc,kIbc->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,ib,kjcb,kIcA->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,Ia,kicA,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,iA,kIca,kjcb->IA', L_bb, R_bb, t1_1_b, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,Ia,ib,jkbc,jkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,Ia,jA,ikbc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ia,jb,ikAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,Ib,ic,jkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jA,ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,Ib,ja,ikAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,Ib,jc,ikAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,iA,Ib,jkac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,iA,ja,jkbc,Ikbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,iA,jb,Ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ia,Ib,jkbc,jkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ia,jA,jkbc,Ikbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ia,jb,jkbc,IkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * \
            np.einsum('ia,ib,Ia,jkbc,jkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ib,Ic,jkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ib,jA,Ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ib,ja,jkbc,IkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ib,jc,IkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,Ib,ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,jA,ib,Ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/12 * \
            np.einsum('ia,jA,ka,Iibc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jA,kb,Iiac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,ja,Ib,ikAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * \
            np.einsum('ia,ja,iA,jkbc,Ikbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,ja,ib,jkbc,IkAc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/3 * \
            np.einsum('ia,ja,kA,Iibc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/6 * \
            np.einsum('ia,ja,kb,IiAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,Ia,ikAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,jb,Ic,ikAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * \
            np.einsum('ia,jb,iA,Ikac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ic,IkAa,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 2/3 * \
            np.einsum('ia,jb,kA,Iiac,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/6 * \
            np.einsum('ia,jb,ka,IiAc,jkbc->IA', L_bb, R_bb, t1_1_b, t2_1_b, t2_1_b, optimize = True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ijab,Ia,ijAb->IA', L_aaaa_u, R_aa, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ijab,iA,Ijab->IA', L_aaaa_u, R_aa, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_aaaa_u, R_aa, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,Ia,ijAb->IA', L_ab, R_aa, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,iA,Ijab->IA', L_ab, R_aa, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_ab, R_aa, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,jb,IiAa->IA', L_ab, R_bb, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += np.einsum('ijab,ia,IjAb->IA', L_bbbb_u, R_bb, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Iiab,jb,jA->IA', L_aa,
                                                    R_aaaa_u, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijAa,jb,Ib->IA', L_aa,
                                                    R_aaaa_u, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,Iiab,jkbc,jkAc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * np.einsum('ia,Iibc,jkAa,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ijab,ikAc,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('ia,Ijbc,ikAa,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,ijAa,jkbc,Ikbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ijAb,Ikac,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,jkbc,IkAc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,ijbc,IkAa,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * np.einsum('ia,jkAa,Iibc,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('ia,jkAb,Iiac,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,jkab,IiAc,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Iiab,jkbc,jkAc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ijab,ikAc,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijAa,jkbc,Ikbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ijAb,Ikac,jkbc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,jkbc,IkAc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ijab,ikAc,kjcb->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Ijbc,ikAa,kjbc->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ijAb,Ikac,kjcb->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,IkAc,kjcb->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ijbc,IkAa,kjbc->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jkAb,Iiac,jkcb->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jkab,IiAc,jkcb->IA',
                                                    L_aa, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ijab,ikAc,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,ijAb,Ikac,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,IkAc,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,ia,jA,Ib->IA', L_aaaa_u, R_aa, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= np.einsum('ijab,jb,iA,Ia->IA', L_ab, R_bb, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,Ijbc,jkbc,kiAa->IA',
                                                    L_bb, R_aaaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,jkAb,jkbc,Iica->IA',
                                                    L_bb, R_aaaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Iiba,jb,jA->IA', L_bb, R_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jiAa,jb,Ib->IA', L_bb, R_ab, t1_1_a, t1_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('ia,Iiba,jkbc,jkAc->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * np.einsum('ia,jiAa,jkbc,Ikbc->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jiba,jkbc,IkAc->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Iiba,jkbc,jkAc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Iibc,jkAa,jkbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,Ijba,kiAc,kjbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,Ijbc,kiAa,kjbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jiAa,jkbc,Ikbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jiAb,Ikca,jkcb->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jiba,jkbc,IkAc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jibc,IkAa,jkbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,jkAa,Iibc,jkbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jkAb,Iica,jkcb->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * np.einsum('ia,jkba,IiAc,jkbc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,IkAc,kjcb->IA',
                                                    L_bb, R_bbbb_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * np.einsum('ia,ijab,IkAc,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,ijbc,IkAa,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * np.einsum('ia,jkab,IiAc,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_b, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,jIbA->IA', L_aaaa_u, R_aa, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,IjAb->IA', L_ab, R_aa, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,Ib,ijaA->IA', L_ab, R_bb, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,jA,iIab->IA', L_ab, R_bb, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,jb,iIaA->IA', L_ab, R_bb, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ijab,Ia,ijAb->IA', L_bbbb_u, R_bb, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ijab,iA,Ijab->IA', L_bbbb_u, R_bb, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += np.einsum('ijab,ia,IjAb->IA', L_bbbb_u, R_bb, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,jkbc,kIcA->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,ijbc,jkbc,kIaA->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,jkab,jkbc,iIcA->IA',
                                                    L_aa, R_aaaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,jkbc,IkAc->IA',
                                                    L_aa, R_aaaa_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iIab,jb,jA->IA', L_aa, R_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ijaA,jb,Ib->IA', L_aa, R_ab, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,iIab,jkcb,jkcA->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,iIbc,jkaA,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ijaA,kjbc,kIbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,kjcb,kIcA->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijbA,kIac,kjbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ijbc,kIaA,kjbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jIab,ikcA,jkcb->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jIbc,ikaA,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jkaA,iIbc,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jkab,iIcA,jkcb->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jkbA,iIac,jkbc->IA',
                                                    L_aa, R_ab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('ia,iIab,jkbc,jkAc->IA',
                                                    L_aa, R_ab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('ia,ijaA,jkbc,Ikbc->IA',
                                                    L_aa, R_ab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,jkbc,IkAc->IA',
                                                    L_aa, R_ab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,Ijbc,ikaA,jkbc->IA',
                                                    L_aa, R_bbbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,jkAb,iIac,jkbc->IA',
                                                    L_aa, R_bbbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,ia,jA,Ib->IA', L_ab, R_aa, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jIba,jkbc,kicA->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jibA,jkbc,kIca->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jiba,jkbc,kIcA->IA',
                                                    L_bb, R_ab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jIba,jkbc,ikAc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jIbc,jkbc,ikAa->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jibA,jkbc,Ikac->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jiba,jkbc,IkAc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jibc,jkbc,IkAa->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,jkbA,jkbc,Iiac->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,jkba,jkbc,IiAc->IA',
                                                    L_bb, R_ab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,Iiab,jb,jA->IA', L_bb,
                                                    R_bbbb_u, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijAa,jb,Ib->IA', L_bb,
                                                    R_bbbb_u, t1_1_b, t1_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,Iiab,jkcb,jkcA->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ijab,kicA,kjcb->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijAa,kjbc,kIbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ijAb,kIca,kjcb->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,kjcb,kIcA->IA',
                                                    L_bb, R_bbbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,Iiab,jkbc,jkAc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * np.einsum('ia,Iibc,jkAa,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,Ijab,ikAc,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('ia,Ijbc,ikAa,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,ijAa,jkbc,Ikbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * np.einsum('ia,ijAb,Ikac,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * np.einsum('ia,ijab,jkbc,IkAc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,ijbc,IkAa,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * np.einsum('ia,jkAa,Iibc,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * np.einsum('ia,jkAb,Iiac,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * np.einsum('ia,jkab,IiAc,jkbc->IA',
                                                    L_bb, R_bbbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= np.einsum('ijab,ia,jA,Ib->IA', L_bbbb_u, R_bb, t1_1_b, t1_1_b, optimize = True)

        #----------------------------------------------------------------------------------------------------------#
############# block- ai
        rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
        rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    return (rdm1_a, rdm1_b)

