import numpy as np
import prism.lib.logger as logger
import time


#This code activate in prism.libsoc.magnetic.compute_properties
def g_minus_general(interface, S, Mu, en_soc, evec_soc):
    ge = interface.g_free_elec

    print("#######################################################")
    print("#######################################################")
    print("                 Using g_minus_general...")
    print("#######################################################")
    print("#######################################################")

    #Figure out which one belongs triplet and which one is singlet
    S_total = []
    ms_total = []
    for i in range(len(S)):
        s = S[i]
        n = int(s*2+1)
        for j in range(n):
            S_total.append(s)
            m = s-j
            ms_total.append(m)
    
    population = evec_soc * np.conj(evec_soc)
    population = np.real(population)
    I = 0
    population_state = np.zeros((len(S), len(evec_soc)))
    for i in range(len(S)):
        multicity = int(S[i]*2 +1)
        for j in range(multicity):
            J = I + j
            population_state[i] += population[J]
        I += multicity

    if len(population_state[:,0]) < 5:
        k = len(population_state[:,0])
    else:
        k = 5

    # Step 1: each column find large row index
    row_idx = np.argpartition(population_state, -k, axis=0)[-k:, :]
    # Step 2: value according to row index
    values = population_state[row_idx, np.arange(population_state.shape[1])]
    # Step 3: large to small order 
    order = np.argsort(-values, axis=0)
    # Step 4: after order row index
    sorted_row_idx = np.take_along_axis(row_idx, order, axis=0)
    values_sort = population_state[sorted_row_idx, np.arange(population_state.shape[1])]
    #print(values_sort
    #print(sorted_row_idx)
    print("\nSOC index = [sf index]")
    print("Start from 0")
    for i in range(4):
        index_value = np.zeros((2,len(sorted_row_idx[:,i])))
        index_value[0] = sorted_row_idx[:,i] 
        index_value[1] = np.round(values_sort[:,i],2)
        print(i, "=", index_value[0], index_value[1])

  
    index_t = []
    index_s = []
    for i in range(4):
        if S[sorted_row_idx[0,i]] == 1:
            index_t.append(i)
        elif S[sorted_row_idx[0,i]] == 0:
            index_s.append(i)
        else:
            raise Exception("Only works for singlet triplet state")

    S_np = np.asarray(S)
    print("index_t=",index_t)
    print("weight_t=", np.round(values_sort[0,index_t],2))
    print("S_t=", S_np[sorted_row_idx[0, index_t]])
    print("index_s=",index_s)
    print("weight_s=", np.round(values_sort[0,index_s],2))
    print("S_s=", S_np[sorted_row_idx[0, index_s]])

    Mu_eff_index = index_t + index_s
    print("\nMu_eff_index=")
    print(Mu_eff_index)
    Mu_eff = Mu[:, Mu_eff_index, :][:, :, Mu_eff_index]

    #Mu_eff = Mu[:,0:4,0:4]

    #Force Hermitian
    #To DO: I don't know why GIAO not Hermitian
    #Mu_eff[0] = np.triu(Mu_eff[0], k=1)
    for i in range(3):
        if np.allclose(Mu_eff[i], np.conj(Mu_eff[i]).T, rtol=0,atol=1e-08):
            print("Mu_eff["+str(i)+"] is Hermitian")
        else:
            print("Mu_eff["+str(i)+"] is not Hermitian")


    print("Mu_eff=")
    print(Mu_eff[0])
    print("####")
    print(Mu_eff[1])
    print("####")
    print(Mu_eff[2])
    print("###########")

    print("Triplet is first")
    if S[0] == 1:
        delta_ST = en_soc[2] - en_soc[3]
    else:
        delta_ST = en_soc[1] - en_soc[0]

    Mu_eff_t = Mu_eff[:,0:3,0:3]
    z_en, z_evec = np.linalg.eigh(Mu_eff_t[2])
    z_en, z_evec = z_en[::-1], z_evec[:, ::-1]
    z_evec_eff = np.zeros((4,4),  dtype='complex') 
    z_evec_eff[0:3,0:3] = z_evec
    z_evec_eff[3,3] = 1
    print("z_evec_eff[3,3]=",z_evec_eff[3,3])
    #Mu_eff_new:(x,y,z) (<0,0|1,1>,<0,0|1,0>,<0,0|1,-1>,<0,0|0,0>)
    Mu_eff_new = np.einsum('ai,kib,bj->kaj',np.conj(z_evec_eff).T , Mu_eff, z_evec_eff)
    Mu_eff_t_new = Mu_eff_new[:,0:3,0:3]
    
    for i in range(3):
        if np.allclose(Mu_eff_new[i], np.conj(Mu_eff_new[i]).T, rtol=0,atol=1e-08):
            print("Mu_eff_new["+str(i)+"] is Hermitian")
        else:
            print("Mu_eff_new["+str(i)+"] is not Hermitian")
    print("Mu_eff_new =")
    print(Mu_eff_new[0])
    print("####")
    print(Mu_eff_new[1])
    print("####")
    print(Mu_eff_new[2])
    coupling_st = np.zeros((3,4), dtype='complex')
    for i in range(3):
        #<0,0|1,1>
        coupling_st[i,0] = Mu_eff_new[i,0,3]
        #<0,0|1,0>
        coupling_st[i,1] = Mu_eff_new[i,1,3]
        #<0,0|1,-1>
        coupling_st[i,2] = Mu_eff_new[i,2,3]
        #<0,0|0,0>
        coupling_st[i,3] = Mu_eff_new[i,3,3]
        #if np.imag(coupling_st[i,1]) > np.real(coupling_st[i,1]):
        #    coupling_st[i,1] = coupling_st[i,1] * 1j

    #Assume only |0,0> has the phase issue
    print("fix |0,0> phase...")
    for i in range(3):
        phase = np.conj(coupling_st[i,1]) / np.abs(coupling_st[i,1]) 
        coupling_st[i] = coupling_st[i] * phase

    print("Make sure new matrix element:")
    print(f"{'<0,0|1,1>':^32}, {'<0,0|1,0>':^32}, {'<0,0|1,-1>':^32}")
    for i in range(3):
        #print("%14.6f, %14.6f, %14.6f (i=%d,coupling)" % (coupling_st[i,0], coupling_st[i,1], coupling_st[i,2], i))
        #print((coupling_st[i,0], coupling_st[i,1], coupling_st[i,2]))
        z0, z1, z2 = coupling_st[i, 0], coupling_st[i, 1], coupling_st[i, 2]

        print(f"({z0.real:14.6f} {z0.imag:+14.6f}j), "
        f"({z1.real:14.6f} {z1.imag:+14.6f}j), "
        f"({z2.real:14.6f} {z2.imag:+14.6f}j) (i={i},coupling)")
    
    print("\n\n")

    print("")
    print("      <0,0|1,1>      <0,0|1,0>       <0,0|1,-1>")
    for i in range(3):
        print("%14.6f, %14.6f, %14.6f (i=%d,coupling)" % (np.abs(coupling_st[i,0]), np.abs(coupling_st[i,1]), np.abs(coupling_st[i,2]), i))
    
    print("\n\n")

    #Compute Triplet g_plus tensor
    g_plus=np.zeros([3,3]) #, dtype='complex'
    S_target = 1
    for i in range(3):
        g_plus[i,0] = np.real(Mu_eff_t_new[i,0,1]) *2/np.sqrt(S_target*2)
        g_plus[i,1] = np.imag(Mu_eff_t_new[i,0,1]) *(-2)/np.sqrt(S_target*2)
        g_plus[i,2] = np.real(Mu_eff_t_new[i,0,0])/S_target
    
    G_plus = np.einsum('km,lm->kl',g_plus,g_plus)
    interface.log.info("g_plus=")
    interface.log.info("%s", np.array2string(g_plus, precision=6, suppress_small=True))
    interface.log.info("G_plus=")
    interface.log.info("%s", np.array2string(G_plus, precision=6, suppress_small=True))
    G_en_plus, G_evec_plus = np.linalg.eigh(G_plus)
    G_sq_en_plus = np.sqrt(G_en_plus)
    interface.log.info("g_plus-tensor principal axes:")
    interface.log.info("%s", np.array2string(G_evec_plus, precision=6, suppress_small=True))
    interface.log.info("%14.3f, %14.3f, %14.3f (g_plus, ppt)" % (1000 * (G_sq_en_plus[0] - ge), 1000 * (G_sq_en_plus[1] - ge), 1000 * (G_sq_en_plus[2] - ge)))
    interface.log.info("%14.6f, %14.6f, %14.6f (g_plus)" % (G_sq_en_plus[0], G_sq_en_plus[1], G_sq_en_plus[2]))



    #Compute Triplet g_minus tensor
    interface.log.info("#########")
    g_minus = np.zeros((3,3)) #, dtype='complex'
    for i in range(3):
        g_minus[i,0] = np.real(coupling_st[i,0]) *np.sqrt(2)
        g_minus[i,1] = np.imag(coupling_st[i,0]) *(-np.sqrt(2))
        g_minus[i,2] = np.real(coupling_st[i,1])


    G_minus = np.einsum('km,lm->kl',g_minus,g_minus)
    interface.log.info("g_minus=")
    interface.log.info("%s", np.array2string(g_minus, precision=6, suppress_small=True))
    interface.log.info("G_minus=")
    interface.log.info("%s", np.array2string(G_minus, precision=6, suppress_small=True))
    G_en_minus, G_evec_minus = np.linalg.eigh(G_minus)
    G_sq_en_minus = np.sqrt(G_en_minus)
    interface.log.info("g_minus-tensor principal axes:")
    interface.log.info("%s", np.array2string(G_evec_minus, precision=6, suppress_small=True))
    interface.log.info("%14.3f, %14.3f, %14.3f (g_minus, ppt)" % (1000 * (G_sq_en_minus[0] - ge), 1000 * (G_sq_en_minus[1] - ge), 1000 * (G_sq_en_minus[2] - ge)))
    interface.log.info("%14.6f, %14.6f, %14.6f (g_minus)" % (G_sq_en_minus[0], G_sq_en_minus[1], G_sq_en_minus[2]))


    #Compute Triplet g_A tensor
    interface.log.info("#########")
    g_A = g_plus + g_minus
    G_A = np.einsum('km,lm->kl',g_A,g_A)
    interface.log.info("g_A=")
    interface.log.info("%s", np.array2string(g_A, precision=6, suppress_small=True))
    interface.log.info("G_A=")
    interface.log.info("%s", np.array2string(G_A, precision=6, suppress_small=True))
    G_en_A, G_evec_A = np.linalg.eigh(G_A)
    G_sq_en_A = np.sqrt(G_en_A)
    interface.log.info("g_A-tensor principal axes:")
    interface.log.info("%s", np.array2string(G_evec_A, precision=6, suppress_small=True))
    interface.log.info("%14.3f, %14.3f, %14.3f (g_A, ppt)" % (1000 * (G_sq_en_A[0] - ge), 1000 * (G_sq_en_A[1] - ge), 1000 * (G_sq_en_A[2] - ge)))
    interface.log.info("%14.6f, %14.6f, %14.6f (g_A)" % (G_sq_en_A[0], G_sq_en_A[1], G_sq_en_A[2]))

    #Compute Triplet g_B tensor
    interface.log.info("#########")
    g_B = g_plus - g_minus
    G_B = np.einsum('km,lm->kl',g_B,g_B)
    interface.log.info("g_B=")
    interface.log.info("%s", np.array2string(g_B, precision=6, suppress_small=True))
    interface.log.info("G_B=")
    interface.log.info("%s", np.array2string(G_B, precision=6, suppress_small=True))
    G_en_B, G_evec_B = np.linalg.eigh(G_B)
    G_sq_en_B = np.sqrt(G_en_B)
    interface.log.info("g_B-tensor principal axes:")
    interface.log.info("%s", np.array2string(G_evec_B, precision=6, suppress_small=True))
    interface.log.info("%14.3f, %14.3f, %14.3f (g_B, ppt)" % (1000 * (G_sq_en_B[0] - ge), 1000 * (G_sq_en_B[1] - ge), 1000 * (G_sq_en_B[2] - ge)))
    interface.log.info("%14.6f, %14.6f, %14.6f (g_B)" % (G_sq_en_B[0], G_sq_en_B[1], G_sq_en_B[2]))


    print("\n\ndelta_ST(cm-1)=",delta_ST*interface.hartree_to_inv_cm)


    #Make coupling_st[i,0] in g_plus coordinate
    coupling_st_plusbasis = G_evec_plus.astype(complex).T @ coupling_st
    print("coupling_st_plusbasis=")
    print("      <0,0|1,1>      <0,0|1,0>       <0,0|1,-1>")
    for i in range(3):
        print("%14.6f, %14.6f, %14.6f (i=%d,coupling_plus)" % (np.abs(coupling_st_plusbasis[i,0]), np.abs(coupling_st_plusbasis[i,1]), np.abs(coupling_st_plusbasis[i,2]), i))


#This code activate in prism.libsoc.casscf_compute.compute_somf_soc
def dAB(interface, S, HSOC, en_sf):
    h2cm = interface.hartree_to_inv_cm 
    S_new = S.copy()
    en_sf_new = en_sf.copy()
    HSOC_new = HSOC.copy()
    
    nstate_sf = len(S_new)
    nstate_soc = len(HSOC_new)

    #Mu_eff = Mu[:, Mu_eff_index, :][:, :, Mu_eff_index]
    #Make sure triplet first and singlet latter
    if S_new[0] == 0:
        print("Singlet is ground state, reorder triplet in first place...")
        S_new[0], S_new[1] = S_new[1], S_new[0]
        en_sf_new[0], en_sf_new[1] = en_sf_new[1], en_sf_new[0]
        new_order = [1, 2, 3, 0] + list(range(4, len(HSOC_new)))
        HSOC_new = HSOC_new[new_order][:, new_order]
    print("S=",S_new)


    # Calculate quantum number 
    S_total = []
    ms_total = []
    multiplicity = []
    I_total = []
    E_spinstate = []
    for i in range(nstate_sf):
        n = int(S_new[i]*2 + 1)
        multiplicity.append(n)
        for j in range(n):
            S_total.append(S_new[i])
            m = S[i]-j
            ms_total.append(m)
            I_total.append(i)
            E_spinstate.append(en_sf_new[i])

    #Heff_test, H_1, H_2 =  h_qd_2nd(HSOC_new, E_spinstate, [0,1,2,3])

    coupling_st_d = np.zeros((3,4), dtype='complex')

    #First order 
    print("HSOC[0:4,0:4]=")
    print(HSOC_new[0:4,0:4])


    #<0,0|1,1>
    coupling_st_d[0,0] = HSOC_new[0,3]
    #<0,0|1,0>
    coupling_st_d[0,1] = HSOC_new[1,3]
    #<0,0|1,-1>
    coupling_st_d[0,2] = HSOC_new[2,3]
    #<0,0|0,0>
    coupling_st_d[0,3] = HSOC_new[3,3]

    #Second order
    #<S|T>
    for i in range(nstate_soc-4):
        #<0,0|H|i><i|H|1,1>/(E1-Ei)
        coupling_st_d[1,0] += HSOC_new[4+i,3] * HSOC_new[0,4+i] / (E_spinstate[0]-E_spinstate[i+4])
        #<0,0|H|i><i|H|1,0>/(E1-Ei)
        coupling_st_d[1,1] += HSOC_new[4+i,3] * HSOC_new[1,4+i] / (E_spinstate[1]-E_spinstate[i+4])
        #<0,0|H|i><i|H|1,-1>/(E1-Ei)
        coupling_st_d[1,2] += HSOC_new[4+i,3] * HSOC_new[2,4+i] / (E_spinstate[2]-E_spinstate[i+4])
        #<0,0|H|i><i|H|0,0>/(E0-Ei)
        coupling_st_d[1,3] += HSOC_new[4+i,3] * HSOC_new[3,4+i] / (E_spinstate[3]-E_spinstate[i+4])
    
    #<T|S>
    for i in range(nstate_soc-4):
        #<1,1|H|i><i|H|0,0>/(E0-Ei)
        coupling_st_d[2,0] += HSOC_new[4+i,0] * HSOC_new[3,4+i] / (E_spinstate[3]-E_spinstate[i+4])
        #<1,0|H|i><i|H|0,0>/(E0-Ei)
        coupling_st_d[2,1] += HSOC_new[4+i,1] * HSOC_new[3,4+i] / (E_spinstate[3]-E_spinstate[i+4])
        #<1,-1|H|i><i|H|0,0>/(E0-Ei)
        coupling_st_d[2,2] += HSOC_new[4+i,2] * HSOC_new[3,4+i] / (E_spinstate[3]-E_spinstate[i+4])
        #<0,0|H|i><i|H|0,0>/(E0-Ei)
        coupling_st_d[2,3] += HSOC_new[4+i,3] * HSOC_new[3,4+i] / (E_spinstate[3]-E_spinstate[i+4])
    
    #In cm-1 unit:
    print("\n\nBelow is in cm-1 unit")
    print("###############################")
    #print("(H1):")
    #print( H_1* h2cm)
    #print("(H2):")
    #print( H_2* h2cm)
    coupling_st_d = coupling_st_d * h2cm
    print("\ncoupling_st_d=")
    print(coupling_st_d)

    print("\n\n\n")
    print("\ncoupling=")
    print(f"{'<0,0|Hsoc|1,1>':^32}, {'<0,0|Hsoc|1,0>':^32}, {'<0,0|Hsoc|1,-1>':^32},, {'<0,0|Hsoc|0,0>':^32}")
    for i in range(3):
        #print("%14.6f, %14.6f, %14.6f (i=%d,coupling)" % (coupling_st[i,0], coupling_st[i,1], coupling_st[i,2], i))
        #print((coupling_st[i,0], coupling_st[i,1], coupling_st[i,2]))
        z0, z1, z2, z3 = coupling_st_d[i, 0], coupling_st_d[i, 1], coupling_st_d[i, 2], coupling_st_d[i, 3]

        print(
        f"({z0.real:14.6f} {z0.imag:+14.6f}j), "
        f"({z1.real:14.6f} {z1.imag:+14.6f}j), "
        f"({z2.real:14.6f} {z2.imag:+14.6f}j), "
        f"({z3.real:14.6f} {z3.imag:+14.6f}j) (i={i},soc_coupling)")

    print("\nabs(coupling)=")
    print("   <0,0|Hsoc|1,1>  <0,0|Hsoc|1,0>  <0,0|Hsoc|1,-1>")
    for i in range(3):
        print("%14.6f, %14.6f, %14.6f (i=%d,soc_coupling_abs)" % (np.abs(coupling_st_d[i,0]), np.abs(coupling_st_d[i,1]), np.abs(coupling_st_d[i,2]), i))

    Total = coupling_st_d[0] + coupling_st_d[1]/2 + coupling_st_d[2]/2
    print("\nTotal=")
    print("   <0,0|Hsoc|1,1>  <0,0|Hsoc|1,0>  <0,0|Hsoc|1,-1>")
    print("%14.6f, %14.6f, %14.6f (soc_coupling_total(cm-1))" % (np.abs(Total[0]), np.abs(Total[1]), np.abs(Total[2])))
    #print("%14.6f, %14.6f, %14.6f (i=%d,soc_coupling_total(cm-1))" % (np.abs(Total[0])*h2cm, np.abs(Total[1])*h2cm, np.abs(Total[2])*h2cm, i))


#This code activate in prism.libsoc.magnetic.compute_properties
def g_minus(interface, S, Mu, en_soc):
    ge = interface.g_free_elec
    #whether singlet or triplet is ground state

    Mu_eff = Mu[:,0:4,0:4]

    #Force Hermitian
    #To DO: I don't know why GIAO not Hermitian
    #Mu_eff[0] = np.triu(Mu_eff[0], k=1)
    for i in range(3):
        if np.allclose(Mu_eff[i], np.conj(Mu_eff[i]).T, rtol=0,atol=1e-08):
            print("Mu_eff["+str(i)+"] is Hermitian")
        else:
            print("Mu_eff["+str(i)+"] is not Hermitian")


    print("Mu_eff=")
    print(Mu_eff[0])
    print("####")
    print(Mu_eff[1])
    print("####")
    print(Mu_eff[2])
    print("###########")

    if S[0] == 1:

        print("Triplet is ground state")
        delta_ST = en_soc[2] - en_soc[3]
        Mu_eff_t = Mu_eff[:,0:3,0:3]

        z_en, z_evec = np.linalg.eigh(Mu_eff_t[2])
        z_en, z_evec = z_en[::-1], z_evec[:, ::-1]

        z_evec_eff = np.zeros((4,4),  dtype='complex') 
        z_evec_eff[0:3,0:3] = z_evec
        z_evec_eff[3,3] = 1
        print("z_evec_eff[3,3]=",z_evec_eff[3,3])

        #Mu_eff_new:(x,y,z) (<0,0|1,1>,<0,0|1,0>,<0,0|1,-1>,<0,0|0,0>)
        Mu_eff_new = np.einsum('ai,kib,bj->kaj',np.conj(z_evec_eff).T , Mu_eff, z_evec_eff)
        Mu_eff_t_new = Mu_eff_new[:,0:3,0:3]
        
        for i in range(3):
            if np.allclose(Mu_eff_new[i], np.conj(Mu_eff_new[i]).T, rtol=0,atol=1e-08):
                print("Mu_eff_new["+str(i)+"] is Hermitian")
            else:
                print("Mu_eff_new["+str(i)+"] is not Hermitian")

        print("Mu_eff_new =")
        print(Mu_eff_new[0])
        print("####")
        print(Mu_eff_new[1])
        print("####")
        print(Mu_eff_new[2])

        coupling_st = np.zeros((3,4), dtype='complex')
        for i in range(3):
            #<0,0|1,1>
            coupling_st[i,0] = Mu_eff_new[i,0,3]
            #<0,0|1,0>
            coupling_st[i,1] = Mu_eff_new[i,1,3]
            #<0,0|1,-1>
            coupling_st[i,2] = Mu_eff_new[i,2,3]
            #<0,0|0,0>
            coupling_st[i,3] = Mu_eff_new[i,3,3]

            #if np.imag(coupling_st[i,1]) > np.real(coupling_st[i,1]):
            #    coupling_st[i,1] = coupling_st[i,1] * 1j


    else:
        print("Singlet is ground state")
        delta_ST = en_soc[1] - en_soc[0]
        Mu_eff_t = Mu_eff[:,1:4,1:4]

        z_en, z_evec = np.linalg.eigh(Mu_eff_t[2])
        z_en, z_evec = z_en[::-1], z_evec[:, ::-1]

        z_evec_eff = np.zeros((4,4), dtype='complex') 
        z_evec_eff[1:4,1:4] = z_evec
        z_evec_eff[0,0] = 1
        print("z_evec_eff[0,0]=",z_evec_eff[0,0])

        #Mu_eff_new:(x,y,z) (<0,0|0,0>,<0,0|1,1>,<0,0|1,0>,<0,0|1,-1>)
        Mu_eff_new = np.einsum('ai,kib,bj->kaj',np.conj(z_evec_eff).T , Mu_eff, z_evec_eff)
        Mu_eff_t_new = Mu_eff_new[:,1:4,1:4]

        for i in range(3):
            if np.allclose(Mu_eff_new[i], np.conj(Mu_eff_new[i]).T, rtol=0,atol=1e-08):
                print("Mu_eff_new["+str(i)+"] is Hermitian")
            else:
                print("Mu_eff_new["+str(i)+"] is not Hermitian")

        print("Mu_eff_new =")
        print(Mu_eff_new[0])
        print("####")
        print(Mu_eff_new[1])
        print("####")
        print(Mu_eff_new[2])


        coupling_st = np.zeros((3,4), dtype='complex')        
        for i in range(3):

            #<0,0|1,1>
            coupling_st[i,0] = Mu_eff_new[i,1,0]
            #<0,0|1,0>
            coupling_st[i,1] = Mu_eff_new[i,2,0]
            #<0,0|1,-1>
            coupling_st[i,2] = Mu_eff_new[i,3,0]
            #<0,0|0,0>
            coupling_st[i,3] = Mu_eff_new[i,0,0]

            #if np.imag(coupling_st[i,1]) > np.real(coupling_st[i,1]):
            #    coupling_st[i,1] = coupling_st[i,1] * 1j

    #Assume only |0,0> has the phase issue
    print("fix |0,0> phase...")
    for i in range(3):
        phase = np.conj(coupling_st[i,1]) / np.abs(coupling_st[i,1]) 
        coupling_st[i] = coupling_st[i] * phase

    print("Make sure new matrix element:")
    print(f"{'<0,0|1,1>':^32}, {'<0,0|1,0>':^32}, {'<0,0|1,-1>':^32}")
    for i in range(3):
        #print("%14.6f, %14.6f, %14.6f (i=%d,coupling)" % (coupling_st[i,0], coupling_st[i,1], coupling_st[i,2], i))
        #print((coupling_st[i,0], coupling_st[i,1], coupling_st[i,2]))
        z0, z1, z2 = coupling_st[i, 0], coupling_st[i, 1], coupling_st[i, 2]

        print(f"({z0.real:14.6f} {z0.imag:+14.6f}j), "
        f"({z1.real:14.6f} {z1.imag:+14.6f}j), "
        f"({z2.real:14.6f} {z2.imag:+14.6f}j) (i={i},coupling)")
    
    print("\n\n")

    print("")
    print("      <0,0|1,1>      <0,0|1,0>       <0,0|1,-1>")
    for i in range(3):
        print("%14.6f, %14.6f, %14.6f (i=%d,coupling)" % (np.abs(coupling_st[i,0]), np.abs(coupling_st[i,1]), np.abs(coupling_st[i,2]), i))
    
    print("\n\n")

    #Compute Triplet g_plus tensor
    g_plus=np.zeros([3,3]) #, dtype='complex'
    S_target = 1
    for i in range(3):
        g_plus[i,0] = np.real(Mu_eff_t_new[i,0,1]) *2/np.sqrt(S_target*2)
        g_plus[i,1] = np.imag(Mu_eff_t_new[i,0,1]) *(-2)/np.sqrt(S_target*2)
        g_plus[i,2] = np.real(Mu_eff_t_new[i,0,0])/S_target
    
    G_plus = np.einsum('km,lm->kl',g_plus,g_plus)
    interface.log.info("g_plus=")
    interface.log.info("%s", np.array2string(g_plus, precision=6, suppress_small=True))
    interface.log.info("G_plus=")
    interface.log.info("%s", np.array2string(G_plus, precision=6, suppress_small=True))
    G_en_plus, G_evec_plus = np.linalg.eigh(G_plus)
    G_sq_en_plus = np.sqrt(G_en_plus)

    interface.log.info("\ng_plus-tensor principal axes:")
    interface.log.info("%s", np.array2string(G_evec_plus, precision=6, suppress_small=True))
    interface.log.info("%14.3f, %14.3f, %14.3f (g_plus, ppt)" % (1000 * (G_sq_en_plus[0] - ge), 1000 * (G_sq_en_plus[1] - ge), 1000 * (G_sq_en_plus[2] - ge)))
    interface.log.info("%14.6f, %14.6f, %14.6f (g_plus)" % (G_sq_en_plus[0], G_sq_en_plus[1], G_sq_en_plus[2]))


    interface.log.info("#########")

    g_minus = np.zeros((3,3)) #, dtype='complex'
    for i in range(3):
        g_minus[i,0] = np.real(coupling_st[i,0]) *np.sqrt(2)
        g_minus[i,1] = np.imag(coupling_st[i,0]) *(-np.sqrt(2))
        g_minus[i,2] = np.real(coupling_st[i,1])


    G_minus = np.einsum('km,lm->kl',g_minus,g_minus)
    interface.log.info("g_minus=")
    interface.log.info("%s", np.array2string(g_minus, precision=6, suppress_small=True))
    interface.log.info("G_minus=")
    interface.log.info("%s", np.array2string(G_minus, precision=6, suppress_small=True))
    G_en_minus, G_evec_minus = np.linalg.eigh(G_minus)
    G_sq_en_minus = np.sqrt(G_en_minus)
    interface.log.info("%14.6f, %14.6f, %14.6f (g_minus)" % (G_sq_en_minus[0], G_sq_en_minus[1], G_sq_en_minus[2]))
    print("delta_ST(cm-1)=",delta_ST*interface.hartree_to_inv_cm)


    #Make coupling_st[i,0] in g_plus coordinate
    coupling_st_plusbasis = G_evec_plus.astype(complex).T @ coupling_st
    print("coupling_st_plusbasis=")
    print("      <0,0|1,1>      <0,0|1,0>       <0,0|1,-1>")
    for i in range(3):
        print("%14.6f, %14.6f, %14.6f (i=%d,coupling_plus)" % (np.abs(coupling_st_plusbasis[i,0]), np.abs(coupling_st_plusbasis[i,1]), np.abs(coupling_st_plusbasis[i,2]), i))

    

def h_qd_2nd(Hall, en_rf, I_eff):

    nstate_eff = len(I_eff)
    Heff = np.zeros((nstate_eff,nstate_eff), dtype='complex')

    #First-order
    H_1 = Hall[ I_eff, :][ :, I_eff]

    #Second-order
    H_2 = np.zeros((nstate_eff,nstate_eff), dtype='complex')
    Index_Q = np.arange(len(Hall))
    Index_Q  = Index_Q[~np.isin(Index_Q , I_eff)]
    for i in range(nstate_eff):
        for j in range(nstate_eff):
            I = I_eff[i]
            J = I_eff[j]
            for K in Index_Q:
                H_2[i,j] +=  Hall[K,I] * Hall[J,K] / (en_rf[J] - en_rf[K])

    Heff = H_1 + H_2

    #Heff_sym = H_1 + H_2 + H_2.T

    return Heff, H_1, H_2

        
        


    

