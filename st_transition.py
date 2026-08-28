import numpy as np
import prism.lib.logger as logger
import time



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

        #Mu_eff_new:(x,y,z) (<0,0|1,-1>,<0,0|1,0>,<0,0|1,1>,<0,0|0,0>)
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

            if np.imag(coupling_st[i,1]) > np.real(coupling_st[i,1]):
                coupling_st[i,1] = coupling_st[i,1] * 1j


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

        #Mu_eff_new:(x,y,z) (<0,0|0,0>,<0,0|1,-1>,<0,0|1,0>,<0,0|1,1>)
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

        #exit()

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

            if np.imag(coupling_st[i,1]) > np.real(coupling_st[i,1]):
                coupling_st[i,1] = coupling_st[i,1] * 1j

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

    
    g_minus_p = np.zeros((3,3)) #, dtype='complex'
    for i in range(3):
        g_minus_p[i,0] = np.real(coupling_st_plusbasis[i,0]) *np.sqrt(2)
        g_minus_p[i,1] = np.imag(coupling_st_plusbasis[i,0]) *(-np.sqrt(2))
        g_minus_p[i,2] = np.real(coupling_st_plusbasis[i,1])


    G_minus = np.einsum('km,lm->kl',g_minus_p,g_minus_p)
    interface.log.info("g_minus_p=")
    interface.log.info("%s", np.array2string(g_minus_p, precision=6, suppress_small=True))
    interface.log.info("G_minus_P=")
    interface.log.info("%s", np.array2string(G_minus, precision=6, suppress_small=True))
    G_en_minus, G_evec_minus = np.linalg.eigh(G_minus)
    G_sq_en_minus = np.sqrt(G_en_minus)
    interface.log.info("%14.6f, %14.6f, %14.6f (g_minus_p)" % (G_sq_en_minus[0], G_sq_en_minus[1], G_sq_en_minus[2]))
    print("delta_ST(cm-1)=",delta_ST*interface.hartree_to_inv_cm)

        

        
        


    

