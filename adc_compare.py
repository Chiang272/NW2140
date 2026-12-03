def make_rdm1_eigenvectors(adc, L, R):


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

    t1_1_a = t1_1_b = None
    if adc.t1[2][0] is not None:
        t1_1_a = adc.t1[2][0]
        t1_1_b = adc.t1[2][1]

# block- ij
    rdm1_a[occ_list_a,occ_list_a] = lib.einsum('m,m->',L_a,R_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('i,j->ij',L_a,R_a,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += lib.einsum('m,m->',L_b,R_b,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] = lib.einsum('m,m->',L_b,R_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('i,j->ij',L_b,R_b,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += lib.einsum('m,m->',L_a,R_a,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += 0.5*lib.einsum('etu,etu->',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += lib.einsum('etu,etu->',L_bab,R_bab,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += lib.einsum('etu,etu->',L_aba,R_aba,optimize=True)
    rdm1_a[occ_list_a,occ_list_a] += 0.5*lib.einsum('etu,etu->',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('eti,etj->ij',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('eti,etj->ij',L_bab,R_bab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('eit,ejt->ij',L_aba,R_aba,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += 0.5*lib.einsum('etu,etu->',L_aaa_u,R_aaa_u,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += lib.einsum('etu,etu->',L_bab,R_bab,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += lib.einsum('etu,etu->',L_aba,R_aba,optimize=True)
    rdm1_b[occ_list_b,occ_list_b] += 0.5*lib.einsum('etu,etu->',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('eti,etj->ij',L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('eti,etj->ij',L_aba,R_aba,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('eit,ejt->ij',L_bab,R_bab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= 0.5* lib.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= 0.5* lib.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('g,g,jhcd,ihcd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] -= lib.einsum('g,g,jhcd,ihcd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += 0.5* lib.einsum('g,h,jgcd,ihcd->ij', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += lib.einsum('g,h,jgcd,ihcd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    temp = np.zeros((nocc_a, nocc_a))
    temp += 0.25* lib.einsum('g,j,ghcd,ihcd->ij',L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    temp += 0.5* lib.einsum('g,j,ghcd,ihcd->ij',L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,:nocc_a] += temp + temp.T
    rdm1_b[:nocc_b,:nocc_b] -= 0.5* lib.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= 0.5* lib.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('g,g,hjcd,hicd->ij', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] -= lib.einsum('g,g,hjcd,hicd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += 0.5* lib.einsum('g,h,jgcd,ihcd->ij', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += lib.einsum('g,h,gjcd,hicd->ij', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    temp = np.zeros((nocc_b, nocc_b))
    temp += 0.25* lib.einsum('g,j,ghcd,ihcd->ij',L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    temp += 0.5* lib.einsum('g,j,hgcd,hicd->ij',L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,:nocc_b] += temp + temp.T

    if t1_1_a is not None:
        temp = 1/2 * lib.einsum('J,i,ia,Ia->IJ', L_a, R_a, t1_1_a, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
        rdm1_a[:nocc_a, :nocc_a] -= lib.einsum('i,i,Ia,Ja->IJ', L_a, R_a, t1_1_a, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, :nocc_a] -= lib.einsum('i,i,Ia,Ja->IJ', L_b, R_b, t1_1_a, t1_1_a, optimize=True)
        rdm1_b[:nocc_b, :nocc_b] -= lib.einsum('i,i,Ia,Ja->IJ', L_a, R_a, t1_1_b, t1_1_b, optimize=True)
        temp = 1/2 * lib.einsum('J,i,ia,Ia->IJ', L_b, R_b, t1_1_b, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, :nocc_b] += temp + temp.T
        rdm1_b[:nocc_b, :nocc_b] -= lib.einsum('i,i,Ia,Ja->IJ', L_b, R_b, t1_1_b, t1_1_b, optimize=True)
        temp = np.zeros((nocc_a, nocc_a))
        temp += lib.einsum('i,aIi,Ja->IJ', L_a, R_aaa_u, t1_1_a, optimize=True)
        temp += lib.einsum('aJi,i,Ia->IJ', L_aba, R_b, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, :nocc_a] -= temp + temp.T
        temp = np.zeros((nocc_b, nocc_b))
        temp += lib.einsum('i,aIi,Ja->IJ', L_a, R_bab, t1_1_b, optimize=True)
        temp += lib.einsum('i,aIi,Ja->IJ', L_b, R_bbb_u, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, :nocc_b] -= temp + temp.T

# block- ab

    rdm1_a[nocc_a:,nocc_a:] = 0.5*lib.einsum('atu,btu->ab', L_aaa_u,R_aaa_u,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += lib.einsum('atu,btu->ab', L_aba,R_aba,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] = 0.5*lib.einsum('atu,btu->ab', L_bbb_u,R_bbb_u,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += lib.einsum('atu,btu->ab', L_bab,R_bab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += 0.5* lib.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += 0.5* lib.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += lib.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] += lib.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= lib.einsum('g,h,hmbc,gmac->ab', L_a,R_a,t2_1_a,t2_1_a,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= lib.einsum('g,h,hmbc,gmac->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_a[nocc_a:,nocc_a:] -= lib.einsum('g,h,mhbc,mgac->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += 0.5* lib.einsum('g,g,hmbc,hmac->ab', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += 0.5* lib.einsum('g,g,hmbc,hmac->ab', L_a,R_a,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += lib.einsum('g,g,hmcb,hmca->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] += lib.einsum('g,g,hmcb,hmca->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= lib.einsum('g,h,hmbc,gmac->ab', L_b,R_b,t2_1_b,t2_1_b,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= lib.einsum('g,h,mhcb,mgca->ab', L_b,R_b,t2_1_ab,t2_1_ab,optimize=True)
    rdm1_b[nocc_b:,nocc_b:] -= lib.einsum('g,h,hmcb,gmca->ab', L_a,R_a,t2_1_ab,t2_1_ab,optimize=True)

    if t1_1_a is not None:
        rdm1_a[nocc_a:, nocc_a:] += lib.einsum('i,i,jA,jB->AB', L_a, R_a, t1_1_a, t1_1_a, optimize=True)
        rdm1_a[nocc_a:, nocc_a:] -= lib.einsum('i,j,iB,jA->AB', L_a, R_a, t1_1_a, t1_1_a, optimize=True)
        rdm1_a[nocc_a:, nocc_a:] += lib.einsum('i,i,jA,jB->AB', L_b, R_b, t1_1_a, t1_1_a, optimize=True)
        rdm1_b[nocc_b:, nocc_b:] += lib.einsum('i,i,jA,jB->AB', L_a, R_a, t1_1_b, t1_1_b, optimize=True)
        rdm1_b[nocc_b:, nocc_b:] += lib.einsum('i,i,jA,jB->AB', L_b, R_b, t1_1_b, t1_1_b, optimize=True)
        rdm1_b[nocc_b:, nocc_b:] -= lib.einsum('i,j,iB,jA->AB', L_b, R_b, t1_1_b, t1_1_b, optimize=True)
        temp = np.zeros((nvir_a, nvir_a))
        temp -= lib.einsum('i,Bij,jA->AB', L_a, R_aaa_u, t1_1_a, optimize=True)
        temp += lib.einsum('Aij,j,iB->AB', L_aba, R_b, t1_1_a, optimize=True)
        rdm1_a[nocc_a:, nocc_a:] += temp + temp.T
        temp = np.zeros((nvir_b, nvir_b))
        temp += lib.einsum('i,Bji,jA->AB', L_a, R_bab, t1_1_b, optimize=True)
        temp -= lib.einsum('i,Bij,jA->AB', L_b, R_bbb_u, t1_1_b, optimize=True)
        rdm1_b[nocc_b:, nocc_b:] += temp + temp.T

# G^100#### block- ia
    rdm1_a[:nocc_a,nocc_a:] = -lib.einsum('n,ani->ia', R_a,L_aaa_u,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += lib.einsum('n,ain->ia', R_b,L_aba,optimize=True)

    rdm1_b[:nocc_b,nocc_b:] = -lib.einsum('n,ani->ia', R_b,L_bbb_u,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += lib.einsum('n,ain->ia', R_a,L_bab,optimize=True)

    rdm1_a[:nocc_a,nocc_a:] -= lib.einsum('g,cgh,ihac->ia', L_a,R_aaa_u,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += lib.einsum('g,chg,ihac->ia', L_a,R_bab,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += lib.einsum('g,chg,ihac->ia', L_b,R_aba,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] -= lib.einsum('g,cgh,ihac->ia', L_b,R_bbb_u,t2_1_ab,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] += 0.5*lib.einsum('i,cgh,ghac->ia', L_a,R_aaa_u,t2_1_a,optimize=True)
    rdm1_a[:nocc_a,nocc_a:] -= lib.einsum('i,chg,ghac->ia', L_a,R_bab,t2_1_ab,optimize=True)

    rdm1_b[:nocc_b,nocc_b:] -= lib.einsum('g,cgh,ihac->ia', L_b,R_bbb_u,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += lib.einsum('g,chg,hica->ia', L_b,R_aba,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += lib.einsum('g,chg,hica->ia', L_a,R_bab,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] -= lib.einsum('g,cgh,hica->ia', L_a,R_aaa_u,t2_1_ab,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] += 0.5*lib.einsum('i,cgh,ghac->ia', L_b,R_bbb_u,t2_1_b,optimize=True)
    rdm1_b[:nocc_b,nocc_b:] -= lib.einsum('i,chg,hgca->ia', L_b,R_aba,t2_1_ab,optimize=True)

    if (adc.approx_trans_moments is False or adc.method == "adc(3)"):
        rdm1_a[:nocc_a,nocc_a:] += lib.einsum('g,g,ia->ia', L_a,R_a,t1_2_a,optimize=True)
        rdm1_a[:nocc_a,nocc_a:] += lib.einsum('g,g,ia->ia', L_b,R_b,t1_2_a,optimize=True)
        rdm1_a[:nocc_a,nocc_a:] -= lib.einsum('g,i,ga->ia', R_a,L_a,t1_2_a,optimize=True)

        rdm1_b[:nocc_b,nocc_b:] += lib.einsum('g,g,ia->ia', L_b,R_b,t1_2_b,optimize=True)
        rdm1_b[:nocc_b,nocc_b:] += lib.einsum('g,g,ia->ia', L_a,R_a,t1_2_b,optimize=True)
        rdm1_b[:nocc_b,nocc_b:] -= lib.einsum('g,i,ga->ia', R_b,L_b,t1_2_b,optimize=True)

    if t1_1_a is not None:
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('i,I,iA->IA', L_a, R_a, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('i,i,IA->IA', L_a, R_a, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('i,i,IA->IA', L_b, R_b, t1_1_a, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('i,i,IA->IA', L_a, R_a, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('i,I,iA->IA', L_b, R_b, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('i,i,IA->IA', L_b, R_b, t1_1_b, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_1_a, t2_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_a, t2_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_a, R_a, t1_1_a, t2_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_1_b, t2_1_ab, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_b, t2_1_ab, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_a, t2_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_b, t2_1_ab, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_1_b, t2_1_ab, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,jIaA->IA', L_a, R_a, t1_1_a, t2_1_ab, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,j,ja,iIaA->IA', L_a, R_a, t1_1_a, t2_1_ab, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_b, t2_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,I,ja,jiaA->IA', L_b, R_b, t1_1_a, t2_1_ab, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,jIaA->IA', L_b, R_b, t1_1_a, t2_1_ab, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_b, R_b, t1_1_b, t2_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_b, t2_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_1_b, t2_1_b, optimize=True)

### 111 ###
    if adc.method in ("adc(2)-x", "adc(3)") and t1_1_a is not None:
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('aij,Aij,Ia->IA', L_aaa_u, R_aaa_u, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,aIi,jA->IA', L_aaa_u, R_aaa_u, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('aij,aij,IA->IA', L_aaa_u, R_aaa_u, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,Aij,Ia->IA', L_aba, R_aba, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,aIj,iA->IA', L_aba, R_aba, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,aij,IA->IA', L_aba, R_aba, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,aiI,jA->IA', L_bab, R_bab, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,aij,IA->IA', L_bab, R_bab, t1_1_a, optimize=True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('aij,aij,IA->IA', L_bbb_u, R_bbb_u, t1_1_a, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('aij,aij,IA->IA', L_aaa_u, R_aaa_u, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,aiI,jA->IA', L_aba, R_aba, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,aij,IA->IA', L_aba, R_aba, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,Aij,Ia->IA', L_bab, R_bab, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,aIj,iA->IA', L_bab, R_bab, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,aij,IA->IA', L_bab, R_bab, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('aij,Aij,Ia->IA', L_bbb_u, R_bbb_u, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,aIi,jA->IA', L_bbb_u, R_bbb_u, t1_1_b, optimize=True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('aij,aij,IA->IA', L_bbb_u, R_bbb_u, t1_1_b, optimize=True)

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
        temp = np.zeros((nocc_a, nocc_a))
        temp += 1/4 * lib.einsum('J,i,Ijab,ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp += 1/4 * lib.einsum('J,i,ijab,Ijab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp -= 1/2 * lib.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp += 1/2 * lib.einsum('i,j,Iiab,Jjab->IJ', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp += 1/2 * lib.einsum('J,i,Ijab,ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/2 * lib.einsum('J,i,ijab,Ijab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp -= 1/2 * lib.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        temp -= lib.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp += lib.einsum('i,j,Iiab,Jjab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
        temp = np.zeros((nocc_b, nocc_b))
        temp -= lib.einsum('i,i,jIab,jJab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp += lib.einsum('i,j,iIab,jJab->IJ', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp -= 1/2 * lib.einsum('i,i,Ijab,Jjab->IJ', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        temp += 1/2 * lib.einsum('J,i,jIab,jiab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/2 * lib.einsum('J,i,jiab,jIab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,i,jIab,jJab->IJ', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/4 * lib.einsum('J,i,Ijab,ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        temp += 1/4 * lib.einsum('J,i,ijab,Ijab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        temp -= 1/2 * lib.einsum('i,i,Ijab,Jjab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        temp += 1/2 * lib.einsum('i,j,Iiab,Jjab->IJ', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += temp + temp.T

        if t1_1_a is not None:
            temp = np.zeros((nocc_a, nocc_a))
            temp += 1/2 * lib.einsum('J,i,Ia,ia->IJ', L_a, R_a, t1_1_a, t1_2_a, optimize=True)
            temp += 1/2 * lib.einsum('J,i,ia,Ia->IJ', L_a, R_a, t1_1_a, t1_2_a, optimize=True)
            temp -= lib.einsum('i,i,Ia,Ja->IJ', L_a, R_a, t1_1_a, t1_2_a, optimize=True)
            temp -= lib.einsum('i,i,Ia,Ja->IJ', L_b, R_b, t1_1_a, t1_2_a, optimize=True)
            temp += 1/6 * lib.einsum('J,i,Ia,jb,ijab->IJ', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/3 * lib.einsum('J,i,ia,jb,Ijab->IJ', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,i,Ia,jb,Jjab->IJ', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
            rdm1_a[:nocc_a, :nocc_a] += 1/3 *  lib.einsum('J,i,Ijab,ia,jb->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] -= 1/6 *  lib.einsum('J,i,ijab,ja,Ib->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += 1/3 *  lib.einsum('i,I,Jjab,ia,jb->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] -= 1/6 *  lib.einsum('i,I,ijab,ja,Jb->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += 1/2 *  lib.einsum('i,i,Ijab,ja,Jb->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += 1/2 *  lib.einsum('i,i,Jjab,ja,Ib->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] -= 1/2 *  lib.einsum('i,j,Iiab,ja,Jb->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] -= 1/2 *  lib.einsum('i,j,Jjab,ia,Ib->IJ', L_a, R_a, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            temp = np.zeros((nocc_a, nocc_a))
            temp -= 1/2 * lib.einsum('i,i,Ia,jb,Jjab->IJ', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,j,Ia,ib,Jjab->IJ', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
            rdm1_a[:nocc_a, :nocc_a] += 1/2 *  lib.einsum('i,i,Ijab,ja,Jb->IJ', L_b, R_b, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += 1/2 *  lib.einsum('i,i,Jjab,ja,Ib->IJ', L_b, R_b, t2_1_a, t1_1_a, t1_1_a,
                optimize=True)
            temp = np.zeros((nocc_b, nocc_b))
            temp -= lib.einsum('i,i,Ia,Ja->IJ', L_a, R_a, t1_1_b, t1_2_b, optimize=True)
            temp += 1/2 * lib.einsum('J,i,Ia,ia->IJ', L_b, R_b, t1_1_b, t1_2_b, optimize=True)
            temp += 1/2 * lib.einsum('J,i,ia,Ia->IJ', L_b, R_b, t1_1_b, t1_2_b, optimize=True)
            temp -= lib.einsum('i,i,Ia,Ja->IJ', L_b, R_b, t1_1_b, t1_2_b, optimize=True)
            temp -= 1/2 * lib.einsum('i,i,ja,Ib,jJab->IJ', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,j,ia,Ib,jJab->IJ', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += temp + temp.T
            rdm1_b[:nocc_b, :nocc_b] += 1/2 *  lib.einsum('i,i,Ijab,ja,Jb->IJ', L_a, R_a, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += 1/2 *  lib.einsum('i,i,Jjab,ja,Ib->IJ', L_a, R_a, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            temp = np.zeros((nocc_b, nocc_b))
            temp += 1/6 * lib.einsum('J,i,ja,Ib,jiab->IJ', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/3 * lib.einsum('J,i,ja,ib,jIab->IJ', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,i,ja,Ib,jJab->IJ', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += temp + temp.T
            rdm1_b[:nocc_b, :nocc_b] += 1/3 *  lib.einsum('J,i,Ijab,ia,jb->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] -= 1/6 *  lib.einsum('J,i,ijab,ja,Ib->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += 1/3 *  lib.einsum('i,I,Jjab,ia,jb->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] -= 1/6 *  lib.einsum('i,I,ijab,ja,Jb->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += 1/2 *  lib.einsum('i,i,Ijab,ja,Jb->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += 1/2 *  lib.einsum('i,i,Jjab,ja,Ib->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] -= 1/2 *  lib.einsum('i,j,Iiab,ja,Jb->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, :nocc_b] -= 1/2 *  lib.einsum('i,j,Jjab,ia,Ib->IJ', L_b, R_b, t2_1_b, t1_1_b, t1_1_b,
                optimize=True)

        ### 021 & 120 ###
        temp = np.zeros((nocc_a, nocc_a))
        temp -= lib.einsum('i,aIi,Ja->IJ', L_a, R_aaa_u, t1_2_a, optimize = True)
        temp -= lib.einsum('aJi,i,Ia->IJ', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
        temp = np.zeros((nocc_b, nocc_b))
        temp -= lib.einsum('i,aIi,Ja->IJ', L_a, R_bab, t1_2_b, optimize = True)
        temp -= lib.einsum('i,aIi,Ja->IJ', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[:nocc_b, :nocc_b] += temp + temp.T

        if t1_1_a is not None:
            temp = np.zeros((nocc_a, nocc_a))
            temp -= 1/2 * lib.einsum('i,aIi,jb,Jjab->IJ', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp += 1/2 * lib.einsum('i,aIj,ib,Jjab->IJ', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp += 1/4 * lib.einsum('J,aij,Ib,ijab->IJ', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp -= lib.einsum('i,aij,Ib,Jjab->IJ', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp -= 1/2 * lib.einsum('i,aIi,jb,Jjab->IJ', L_a, R_aaa_u, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('aJi,i,jb,Ijab->IJ', L_aba, R_b, t1_1_a, t2_1_a, optimize=True)
            temp += lib.einsum('aij,j,Jb,Iiab->IJ', L_aba, R_b, t1_1_a, t2_1_a, optimize=True)
            temp -= 1/2 * lib.einsum('aJi,i,jb,Ijab->IJ', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('aJi,j,jb,Iiab->IJ', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,ajI,ib,Jjba->IJ', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('J,aij,Ib,jiba->IJ', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp -= lib.einsum('i,aji,Ib,Jjba->IJ', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp += lib.einsum('i,aij,Ib,Jjba->IJ', L_b, R_bbb_u, t1_1_a, t2_1_ab, optimize=True)
            rdm1_a[:nocc_a, :nocc_a] += temp + temp.T
            temp = np.zeros((nocc_b, nocc_b))
            temp += lib.einsum('i,aij,Ib,jJab->IJ', L_a, R_aaa_u, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('aij,I,Jb,ijab->IJ', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('aiJ,j,jb,iIab->IJ', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp -= lib.einsum('aij,j,Jb,iIab->IJ', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,aIi,jb,jJba->IJ', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,aIj,ib,jJba->IJ', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,aIi,jb,Jjab->IJ', L_a, R_bab, t1_1_b, t2_1_b, optimize=True)
            temp += lib.einsum('i,aji,Ib,Jjab->IJ', L_a, R_bab, t1_1_b, t2_1_b, optimize=True)
            temp -= 1/2 * lib.einsum('i,aIi,jb,jJba->IJ', L_b, R_bbb_u, t1_1_a, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,aIi,jb,Jjab->IJ', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp += 1/2 * lib.einsum('i,aIj,ib,Jjab->IJ', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp += 1/4 * lib.einsum('J,aij,Ib,ijab->IJ', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp -= lib.einsum('i,aij,Ib,Jjab->IJ', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            rdm1_b[:nocc_b, :nocc_b] += temp + temp.T

# block- ab
        ### 030 ###
        temp = np.zeros((nvir_a, nvir_a))
        temp += 1/2 * lib.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp -= lib.einsum('i,j,ikBa,jkAa->AB', L_a, R_a, t2_1_a, t2_2_a, optimize = True)
        temp += lib.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,j,ikBa,jkAa->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/2 * lib.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_a, t2_2_a, optimize = True)
        temp += lib.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,j,kiBa,kjAa->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += temp + temp.T
        temp = np.zeros((nvir_b, nvir_b))
        temp += lib.einsum('i,i,jkaA,jkaB->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,j,ikaB,jkaA->AB', L_a, R_a, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/2 * lib.einsum('i,i,jkAa,jkBa->AB', L_a, R_a, t2_1_b, t2_2_b, optimize = True)
        temp += lib.einsum('i,i,jkaA,jkaB->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp -= lib.einsum('i,j,kiaB,kjaA->AB', L_b, R_b, t2_1_ab, t2_2_ab, optimize = True)
        temp += 1/2 * lib.einsum('i,i,jkAa,jkBa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        temp -= lib.einsum('i,j,ikBa,jkAa->AB', L_b, R_b, t2_1_b, t2_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += temp + temp.T

        if t1_1_a is not None:
            temp = np.zeros((nvir_a, nvir_a))
            temp += lib.einsum('i,i,jA,jB->AB', L_a, R_a, t1_1_a, t1_2_a, optimize=True)
            temp -= lib.einsum('i,j,iB,jA->AB', L_a, R_a, t1_1_a, t1_2_a, optimize=True)
            temp += lib.einsum('i,i,jA,jB->AB', L_b, R_b, t1_1_a, t1_2_a, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jA,ka,jkBa->AB', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,iB,ka,jkAa->AB', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jkAa,jB,ka->AB', L_a, R_a, t2_1_a, t1_1_a, t1_1_a, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,ikBa,jA,ka->AB', L_a, R_a, t2_1_a, t1_1_a, t1_1_a, optimize=True)
            temp += 1/2 * lib.einsum('i,j,ikBa,ja,kA->AB', L_a, R_a, t2_1_a, t1_1_a, t1_1_a, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jA,ka,jkBa->AB', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,kA,ja,kiBa->AB', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jkAa,jB,ka->AB', L_b, R_b, t2_1_a, t1_1_a, t1_1_a, optimize=True)
            rdm1_a[nocc_a:, nocc_a:] += temp + temp.T
            temp = np.zeros((nvir_b, nvir_b))
            temp += lib.einsum('i,i,jA,jB->AB', L_a, R_a, t1_1_b, t1_2_b, optimize=True)
            temp += lib.einsum('i,i,jA,jB->AB', L_b, R_b, t1_1_b, t1_2_b, optimize=True)
            temp -= lib.einsum('i,j,iB,jA->AB', L_b, R_b, t1_1_b, t1_2_b, optimize=True)
            temp += 1/2 * lib.einsum('i,i,ja,kA,jkaB->AB', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,ia,kB,jkaA->AB', L_a, R_a, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jkAa,jB,ka->AB', L_a, R_a, t2_1_b, t1_1_b, t1_1_b, optimize=True)
            temp += 1/2 * lib.einsum('i,i,ja,kA,jkaB->AB', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,ka,iB,kjaA->AB', L_b, R_b, t1_1_a, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,i,jkAa,jB,ka->AB', L_b, R_b, t2_1_b, t1_1_b, t1_1_b, optimize=True)
            temp -= 1/2 * lib.einsum('i,j,ikBa,jA,ka->AB', L_b, R_b, t2_1_b, t1_1_b, t1_1_b, optimize=True)
            temp += 1/2 * lib.einsum('i,j,ikBa,ja,kA->AB', L_b, R_b, t2_1_b, t1_1_b, t1_1_b, optimize=True)
            rdm1_b[nocc_b:, nocc_b:] += temp + temp.T

        ### 021 & 120 ###
        temp = np.zeros((nvir_a, nvir_a))
        temp -= lib.einsum('i,Bij,jA->AB', L_a, R_aaa_u, t1_2_a, optimize = True)
        temp += lib.einsum('Aij,j,iB->AB', L_aba, R_b, t1_2_a, optimize = True)
        rdm1_a[nocc_a:, nocc_a:] += temp + temp.T
        temp = np.zeros((nvir_b, nvir_b))
        temp += lib.einsum('i,Bji,jA->AB', L_a, R_bab, t1_2_b, optimize = True)
        temp -= lib.einsum('i,Bij,jA->AB', L_b, R_bbb_u, t1_2_b, optimize = True)
        rdm1_b[nocc_b:, nocc_b:] += temp + temp.T

        if t1_1_a is not None:
            temp = np.zeros((nvir_a, nvir_a))
            temp -= 1/2 * lib.einsum('i,Bij,ka,jkAa->AB', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp -= 1/4 * lib.einsum('i,Bjk,ia,jkAa->AB', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp += lib.einsum('i,aij,kB,jkAa->AB', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp += 1/2 * lib.einsum('i,ajk,iB,jkAa->AB', L_a, R_aaa_u, t1_1_a, t2_1_a, optimize=True)
            temp -= 1/2 * lib.einsum('i,Bij,ka,jkAa->AB', L_a, R_aaa_u, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('Aij,j,ka,ikBa->AB', L_aba, R_b, t1_1_a, t2_1_a, optimize=True)
            temp -= lib.einsum('aij,j,kA,ikBa->AB', L_aba, R_b, t1_1_a, t2_1_a, optimize=True)
            temp += 1/2 * lib.einsum('Aij,j,ka,ikBa->AB', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('Aij,k,ka,ijBa->AB', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp += lib.einsum('i,aji,kB,kjAa->AB', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp -= lib.einsum('i,ajk,iB,kjAa->AB', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp -= lib.einsum('i,aij,kB,kjAa->AB', L_b, R_bbb_u, t1_1_a, t2_1_ab, optimize=True)
            rdm1_a[nocc_a:, nocc_a:] += temp + temp.T
            temp = np.zeros((nvir_b, nvir_b))
            temp -= lib.einsum('i,aij,kB,jkaA->AB', L_a, R_aaa_u, t1_1_b, t2_1_ab, optimize=True)
            temp += lib.einsum('aij,j,kA,ikaB->AB', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp -= lib.einsum('aij,k,kA,ijaB->AB', L_aba, R_b, t1_1_b, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,Bji,ka,kjaA->AB', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,Bjk,ia,kjaA->AB', L_a, R_bab, t1_1_a, t2_1_ab, optimize=True)
            temp += 1/2 * lib.einsum('i,Bji,ka,jkAa->AB', L_a, R_bab, t1_1_b, t2_1_b, optimize=True)
            temp -= lib.einsum('i,aji,kB,jkAa->AB', L_a, R_bab, t1_1_b, t2_1_b, optimize=True)
            temp -= 1/2 * lib.einsum('i,Bij,ka,kjaA->AB', L_b, R_bbb_u, t1_1_a, t2_1_ab, optimize=True)
            temp -= 1/2 * lib.einsum('i,Bij,ka,jkAa->AB', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp -= 1/4 * lib.einsum('i,Bjk,ia,jkAa->AB', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp += lib.einsum('i,aij,kB,jkAa->AB', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            temp += 1/2 * lib.einsum('i,ajk,iB,jkAa->AB', L_b, R_bbb_u, t1_1_b, t2_1_b, optimize=True)
            rdm1_b[nocc_b:, nocc_b:] += temp + temp.T

# block- ia
        ### 030 ###
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,j,ja,IiAa->IA', L_a, R_a, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_2_b, t2_1_ab, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,i,ja,jIaA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,j,ja,iIaA->IA', L_a, R_a, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,I,ja,jiaA->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,i,ja,jIaA->IA', L_b, R_b, t1_2_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,I,ja,ijAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_2_b, t2_1_b, optimize = True)

        if adc.approx_trans_moments is False:
            rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('i,I,iA->IA', L_a, R_a, t1_3_a, optimize = True)
            rdm1_a[:nocc_a, nocc_a:] += lib.einsum('i,i,IA->IA', L_a, R_a, t1_3_a, optimize = True)
            rdm1_a[:nocc_a, nocc_a:] += lib.einsum('i,i,IA->IA', L_b, R_b, t1_3_a, optimize = True)
            rdm1_b[:nocc_b, nocc_b:] += lib.einsum('i,i,IA->IA', L_a, R_a, t1_3_b, optimize = True)
            rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('i,I,iA->IA', L_b, R_b, t1_3_b, optimize = True)
            rdm1_b[:nocc_b, nocc_b:] += lib.einsum('i,i,IA->IA', L_b, R_b, t1_3_b, optimize = True)

        if t1_1_a is not None:
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_1_a, t2_2_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_a, t2_2_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_a, R_a, t1_1_a, t2_2_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_a, R_a, t1_1_b, t2_2_ab, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_b, t2_2_ab, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_a, t2_2_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_b, t2_2_ab, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_1_b, t2_2_ab, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,I,ia,jA,ja->IA', L_a, R_a, t1_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,Ia,jA,ja->IA', L_a, R_a, t1_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,j,iA,ja,Ia->IA', L_a, R_a, t1_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/12 *  lib.einsum('i,I,ia,jkab,jkAb->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/12 *  lib.einsum('i,I,jA,ikab,jkab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,I,ja,ikAb,jkab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 2/3 *  lib.einsum('i,j,Ia,ikAb,jkab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/4 *  lib.einsum('i,j,iA,jkab,Ikab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ia,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/3 *  lib.einsum('i,j,kA,Iiab,jkab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,j,ka,IiAb,jkab->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,I,ia,jkab,jkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,I,jA,ikab,jkab->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,I,ja,ikAb,jkab->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 2/3 *  lib.einsum('i,j,Ia,ikAb,jkab->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,j,iA,jkab,Ikab->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ia,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,I,ja,ikAb,kjba->IA', L_a, R_a, t1_1_b, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,IkAb,kjba->IA', L_a, R_a, t1_1_b, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ka,IiAb,jkba->IA', L_a, R_a, t1_1_b, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,I,ja,ikAb,jkab->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,IkAb,jkab->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,Ia,jA,ja->IA', L_b, R_b, t1_1_a, t1_1_a, t1_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_b, R_b, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_b, R_b, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_b, R_b, t1_1_a, t2_1_a, t2_1_a,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 2/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 2/3 *  lib.einsum('i,j,Ia,kiAb,kjab->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 2/3 *  lib.einsum('i,j,kA,Iiab,kjab->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ka,IiAb,kjab->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,IkAb,kjba->IA', L_b, R_b, t1_1_b, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ia,IkAb,kjba->IA', L_b, R_b, t1_1_b, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,i,ja,IkAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/6 *  lib.einsum('i,j,ia,IkAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += 1/6 *  lib.einsum('i,j,ka,IiAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,jIaA->IA', L_a, R_a, t1_1_a, t2_2_ab, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,j,ja,iIaA->IA', L_a, R_a, t1_1_a, t2_2_ab, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_a, R_a, t1_1_b, t2_2_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,I,ja,jiaA->IA', L_b, R_b, t1_1_a, t2_2_ab, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,jIaA->IA', L_b, R_b, t1_1_a, t2_2_ab, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,I,ja,ijAa->IA', L_b, R_b, t1_1_b, t2_2_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,i,ja,IjAa->IA', L_b, R_b, t1_1_b, t2_2_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,j,ja,IiAa->IA', L_b, R_b, t1_1_b, t2_2_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,kIbA->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ia,jkab,kIbA->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,j,ka,jkab,iIbA->IA', L_a, R_a, t1_1_a, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ia,jkab,IkAb->IA', L_a, R_a, t1_1_a, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,Ia,jA,ja->IA', L_a, R_a, t1_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,Ia,jkba,jkbA->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,jA,kjab,kIab->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,kjba,kIbA->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 2/3 *  lib.einsum('i,j,Ia,ikbA,jkba->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 2/3 *  lib.einsum('i,j,kA,iIab,jkab->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ka,iIbA,jkba->IA', L_a, R_a, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_a, R_a, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_a, R_a, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_a, R_a, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,I,ja,jkab,kibA->IA', L_b, R_b, t1_1_a, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,kIbA->IA', L_b, R_b, t1_1_a, t2_1_a, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,I,ja,jkab,ikAb->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ka,kjab,IiAb->IA', L_b, R_b, t1_1_a, t2_1_ab, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,I,ia,jA,ja->IA', L_b, R_b, t1_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,Ia,jA,ja->IA', L_b, R_b, t1_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,j,iA,ja,Ia->IA', L_b, R_b, t1_1_b, t1_1_b, t1_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,I,ia,jkba,jkbA->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,I,jA,kiab,kjab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,I,ja,kibA,kjba->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,Ia,jkba,jkbA->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 2/3 *  lib.einsum('i,i,jA,kjab,kIab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,kjba,kIbA->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 2/3 *  lib.einsum('i,j,Ia,kibA,kjba->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,j,iA,kjab,kIab->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ia,kjba,kIbA->IA', L_b, R_b, t1_1_b, t2_1_ab, t2_1_ab,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/12 *  lib.einsum('i,I,ia,jkab,jkAb->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/12 *  lib.einsum('i,I,jA,ikab,jkab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,I,ja,ikAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/3 *  lib.einsum('i,i,Ia,jkab,jkAb->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/3 *  lib.einsum('i,i,jA,jkab,Ikab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,i,ja,jkab,IkAb->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 2/3 *  lib.einsum('i,j,Ia,ikAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/4 *  lib.einsum('i,j,iA,jkab,Ikab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/6 *  lib.einsum('i,j,ia,jkab,IkAb->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/3 *  lib.einsum('i,j,kA,Iiab,jkab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/6 *  lib.einsum('i,j,ka,IiAb,jkab->IA', L_b, R_b, t1_1_b, t2_1_b, t2_1_b,
                optimize=True)

        ### 021 & 120 ###
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('aij,I,ijAa->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,i,IjAa->IA', L_aaa_u, R_a, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,j,IiAa->IA', L_aba, R_b, t2_2_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,I,jiAa->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,j,IiAa->IA', L_bab, R_a, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,i,IjAa->IA', L_bbb_u, R_b, t2_2_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/4 * lib.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/8 * lib.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * lib.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * lib.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,ajI,ikAb,kjba->IA',
                                                    L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aji,IkAb,kjba->IA',
                                                    L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,ajk,IiAb,kjba->IA',
                                                    L_a, R_bab, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,ajI,ikAb,jkab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aji,IkAb,jkab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * lib.einsum('i,Aji,jkab,Ikab->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * lib.einsum('i,aIi,jkab,jkAb->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aji,jkab,IkAb->IA', L_b, R_aba, t2_1_a, t2_1_a, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,Aji,jkab,Ikab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aIj,kiAb,kjab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] += 1/2 * lib.einsum('i,aji,jkab,IkAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aij,IkAb,kjba->IA',
                                                    L_b, R_bbb_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/2 * lib.einsum('i,aij,IkAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_a[:nocc_a, nocc_a:] -= 1/4 * lib.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_b, optimize = True)

        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,i,jIaA->IA', L_aaa_u, R_a, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,I,ijaA->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,j,iIaA->IA', L_aba, R_b, t2_2_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,j,IiAa->IA', L_bab, R_a, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('aij,I,ijAa->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,i,IjAa->IA', L_bbb_u, R_b, t2_2_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aij,jkab,kIbA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * lib.einsum('i,ajk,jkab,iIbA->IA',
                                                    L_a, R_aaa_u, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aij,jkab,IkAb->IA',
                                                    L_a, R_aaa_u, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,Aji,kjab,kIab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,Ajk,iIab,kjab->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aIi,jkba,jkbA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aIj,ikbA,jkba->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aji,kjba,kIbA->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,ajk,iIbA,kjba->IA',
                                                    L_a, R_bab, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * lib.einsum('i,Aji,jkab,Ikab->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * lib.einsum('i,aIi,jkab,jkAb->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aji,jkab,IkAb->IA', L_a, R_bab, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,ajI,jkab,kibA->IA',
                                                    L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aji,jkab,kIbA->IA',
                                                    L_b, R_aba, t2_1_a, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,ajI,jkab,ikAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aji,jkab,IkAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,ajk,jkab,IiAb->IA',
                                                    L_b, R_aba, t2_1_ab, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,Aij,kjab,kIab->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aIi,jkba,jkbA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aIj,kibA,kjba->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aij,kjba,kIbA->IA',
                                                    L_b, R_bbb_u, t2_1_ab, t2_1_ab, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/4 * lib.einsum('i,Aij,jkab,Ikab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/8 * lib.einsum('i,Ajk,Iiab,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * lib.einsum('i,aIi,jkab,jkAb->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] += 1/2 * lib.einsum('i,aIj,ikAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/2 * lib.einsum('i,aij,jkab,IkAb->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)
        rdm1_b[:nocc_b, nocc_b:] -= 1/4 * lib.einsum('i,ajk,IiAb,jkab->IA',
                                                    L_b, R_bbb_u, t2_1_b, t2_1_b, optimize = True)

        if t1_1_a is not None:
            rdm1_a[:nocc_a, nocc_a:] += 1/2 *  lib.einsum('i,Aij,ja,Ia->IA', L_a, R_aaa_u, t1_1_a, t1_1_a,
                                                          optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,aIi,ja,jA->IA', L_a, R_aaa_u, t1_1_a, t1_1_a,
                                                          optimize=True)
            rdm1_a[:nocc_a, nocc_a:] += lib.einsum('aij,i,Ia,jA->IA', L_aaa_u, R_a, t1_1_a, t1_1_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= lib.einsum('aij,j,Ia,iA->IA', L_aba, R_b, t1_1_a, t1_1_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,Aji,ja,Ia->IA', L_b, R_aba, t1_1_a, t1_1_a, optimize=True)
            rdm1_a[:nocc_a, nocc_a:] -= 1/2 *  lib.einsum('i,aIi,ja,jA->IA', L_b, R_aba, t1_1_a, t1_1_a, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,Aji,ja,Ia->IA', L_a, R_bab, t1_1_b, t1_1_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,aIi,ja,jA->IA', L_a, R_bab, t1_1_b, t1_1_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += 1/2 *  lib.einsum('i,Aij,ja,Ia->IA', L_b, R_bbb_u, t1_1_b, t1_1_b,
                                                          optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= 1/2 *  lib.einsum('i,aIi,ja,jA->IA', L_b, R_bbb_u, t1_1_b, t1_1_b,
                                                          optimize=True)
            rdm1_b[:nocc_b, nocc_b:] -= lib.einsum('aij,j,Ia,iA->IA', L_bab, R_a, t1_1_b, t1_1_b, optimize=True)
            rdm1_b[:nocc_b, nocc_b:] += lib.einsum('aij,i,Ia,jA->IA', L_bbb_u, R_b, t1_1_b, t1_1_b, optimize=True)

    # block- ai
    rdm1_a[nocc_a:,:nocc_a] = rdm1_a[:nocc_a,nocc_a:].T
    rdm1_b[nocc_b:,:nocc_b] = rdm1_b[:nocc_b,nocc_b:].T

    return (rdm1_a, rdm1_b)