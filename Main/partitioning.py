import numpy as np

#####################################################################################
"""
Mineral/melt partitioning for 1D-PIE (called from interior_evolution.py)

Order of the elements in all functions: U, K, Th, Ce, La, Sm, Eu, Lu
(H2O is partitioned like Ce)
"""
#####################################################################################


#####################################################################################
def calculate_bulk_D(s, D_Ol, D_Opx, D_Cpx, D_Grt):
    """Bulk mineral/melt partition coefficient from the mineral modes (wt%)
    of olivine, orthopyroxene, clinopyroxene and garnet"""
#####################################################################################

    D_bulk = s.Ol/100*D_Ol + s.Opx/100*D_Opx + s.Cpx/100*D_Cpx + s.Grt/100*D_Grt

    return D_bulk


#####################################################################################
def calculate_constant_Ds(s):
    """Bulk partition coefficients from constant literature values
    (partitioning_calc = 'no')"""
#####################################################################################

    D_U  = calculate_bulk_D(s, s.D_U_Ol,  s.D_U_Opx,  s.D_U_Cpx_const,  s.D_U_Grt)
    D_K  = calculate_bulk_D(s, s.D_K_Ol,  s.D_K_Opx,  s.D_K_Cpx_const,  s.D_K_Grt)
    D_Th = calculate_bulk_D(s, s.D_Th_Ol, s.D_Th_Opx, s.D_Th_Cpx_const, s.D_Th_Grt)
    D_Ce = calculate_bulk_D(s, s.D_Ce_Ol, s.D_Ce_Opx, s.D_Ce_Cpx_const, s.D_Ce_Grt)
    D_La = calculate_bulk_D(s, s.D_La_Ol, s.D_La_Opx, s.D_La_Cpx_const, s.D_La_Grt)
    D_Sm = calculate_bulk_D(s, s.D_Sm_Ol, s.D_Sm_Opx, s.D_Sm_Cpx_const, s.D_Sm_Grt)
    D_Eu = calculate_bulk_D(s, s.D_Eu_Ol, s.D_Eu_Opx, s.D_Eu_Cpx_const, s.D_Eu_Grt)
    D_Lu = calculate_bulk_D(s, s.D_Lu_Ol, s.D_Lu_Opx, s.D_Lu_Cpx_const, s.D_Lu_Grt)

    return D_U, D_K, D_Th, D_Ce, D_La, D_Sm, D_Eu, D_Lu


#####################################################################################
def calculate_cpx_Ds(s, P, T):
    """P-T-X dependent clinopyroxene/melt partition coefficients with the
    lattice strain model (Wood & Blundy 1997, Wood 2014, Schmidt & Noack 2021)
    P: pressure in Pa
    T: temperature in K"""
#####################################################################################

    # Melt components, normalized to 6 oxygens
    # oxide order: SiO2, TiO2, Al2O3, Cr2O3, FeO, MnO, MgO, CaO, Na2O, K2O
    mol_ox = np.divide(s.wt_perc_comp, s.wt_perc_molm)
    oxy = np.multiply(mol_ox, s.n_oxy)
    S_ox = sum(oxy)  # Sum of mole oxygen
    cat = np.multiply(mol_ox, s.n_cat)

    norm = 6  # calculated to 6 oxygens
    mol = (norm*cat)/S_ox

    JD = mol[8]; #NaAlSi2O6, Na
    KT = mol[9]; #KAlSi2O6, K
    CT = mol[1]; #CaTiSi2O6, Ti
    CATS = mol[2] - 2*CT - JD - KT; #CaAl2SiO6, Al - 2Ti - Na - K
    DI = mol[7] - CT; #Ca(Mg,Fe,Mn)Si2O6, Ca-CaAl2SiO6-CT
    OL = 1/3*(mol[1] + mol[4] + mol[5] - DI); #(Mg,Fe,Mn)3Si1.5O6, 1/3(Mg + Fe + Mn - Ca(Mg,Fe,Mn)Si2O6
    QZ = 1/3*(mol[0] - 2*KT - 2*JD - 2*DI - CATS - 1.5*OL); #Si3O6, 1/3*(Si - 2*K - 2*Na - 2Ca(Mg,Fe,Mn)Si2O6 - CaAl2SiO6 - 1.5*(Mg,Fe,Mn)3Si1.5O6)

    sum_melt = JD+KT+CT+CATS+DI+OL+QZ
    JD   = JD/sum_melt
    KT   = KT/sum_melt
    CT   = CT/sum_melt
    CATS = CATS/sum_melt
    DI   = DI/sum_melt
    OL   = OL/sum_melt
    QZ   = QZ/sum_melt

    #mole fraction of NaAlSi2O6 in the crystal
    X_Jd = JD*np.exp((10367 + 2100*P/1e9 - 165*(P/1e9)**2)/T - 10.27 + 0.358*P/1e9 - 0.0184*(P/1e9)**2)

    #Ti content of cpx on M1 site
    X_Ti = CT*(0.374 + 1.5*X_Jd)

    #Cr in crystal M1 site
    X_Cr = 5*mol[3]

    # molar fraction of Al on M1 lattice site
    X_Al_M1 = CATS + JD

    #calculate Mg_cpx and magnesium number Mg_nr
    Mg_nr = s.wt_perc_comp[6]/(s.wt_perc_comp[6] + s.wt_perc_comp[4])
    A = Mg_nr/(1 - Mg_nr)
    B = 0.108 + 0.323*Mg_nr
    Mg_cpx = A/(A + B)

    #activity of CaAl2SiO6 component in cpx
    a_cats = (CT + CATS + DI)*(CATS + JD + KT)*np.exp((76469 - 62.078*T + 12430*P/1e9 - 870*(P/1e9)**2)/(s.R_gas*T))
    if a_cats > 0.4:
        a_cats = 0.4

    #activity of CaMgSi2O6
    a_Di = DI*Mg_nr*np.exp((132650 - 82.152*T + 13860*P/1e9 - 1130*(P/1e9)**2)/(s.R_gas*T))

    #amount of Ca in M2 site
    X_Ca = (a_cats*Mg_nr + a_Di)/(Mg_cpx*(1 - X_Cr - X_Ti))

    #Mg on M1 site
    X_Mg = Mg_nr*(1 - X_Cr - X_Ti - (a_cats/X_Ca))

    # "reference coefficient", Eq 24 for general use, Schmidt and Noack 2021
    D_Na = np.exp(((2183 + 2517*P/1e9 - 157*(P/1e9)**2)/T) - 4.575 - 0.5149*P/1e9 + 0.0475*(P/1e9)**2)
   # D_Na = np.exp(((2508 + 2333*P/1e9 - 138.5*(P/1e9)**2)/T) - 4.514 - 0.4791*P/1e9 + 0.0415*(P/1e9)**2) # "reference coefficient", Eq 25 along solidus, Schmidt and Noack 2021

    # K
    R0_K = (((0.974 + 0.067*X_Ca) - 0.051*X_Al_M1)+0.12)*1e-10 #1+ = 3+ + 0.12
    E_K = (318.6 + 6.9*P/1e9 - 0.036*T)/3 #GPa
    D_K_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_K*1e9*(0.5*R0_K*(s.R_Na**2-s.R_K**2) + 1/3*(s.R_K**3 - s.R_Na**3)))/(s.R_gas*T))  #Wood 2014 1+ charge ion

    # Th
    R0_Th = (((0.974 + 0.067*X_Ca) - 0.051*X_Al_M1))*1e-10
    E_Th = (318.6 + 6.9*P/1e9 - 0.036*T)*(2/3)
    gamma_Th = np.exp((4*np.pi*E_Th*1e9*s.NA)/(s.R_gas*T)*(R0_Th/2*(s.R_Th - R0_Th)**2 + 1/3*(s.R_Th - R0_Th)**3))
    gamma_Mg = np.exp(902*(1 - X_Mg)**2/T)
    D_Th_Cpx = Mg_nr/(gamma_Th*X_Mg*gamma_Mg)*np.exp((214790 - 175.7*T + 16420*P/1e9-1500*(P/1e9)**2)/(s.R_gas*T))

    # U
    R0_U = (((0.974 + 0.067*X_Ca) - 0.051*X_Al_M1))*1e-10
    E_U = (318.6 + 6.9*P/1e9 - 0.036*T)*(2/3)
    D_U_Cpx = (D_Th_Cpx*np.exp((-4*np.pi*s.NA*E_U*1e9*(0.5*R0_U*(s.R_Th**2-s.R_U**2) + 1/3*(s.R_U**3 - s.R_Th**3)))/(s.R_gas*T)))

    # Ce (H2O)
    R0_Ce = (((0.974 + 0.067*X_Ca) - 0.051*X_Al_M1))*1e-10     #3+
    E_Ce = (318.6 + 6.9*P/1e9 - 0.036*T)
    D_Ce_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_Ce*1e9*(0.5*R0_Ce*(s.R_Ce-R0_Ce)**2 + 1/3*(s.R_Ce-R0_Ce)**3))/(s.R_gas*T))

    # REE without Ce (all 3+ & VIII coordinated)
    R0_3 = (((0.974 + 0.067*X_Ca) - 0.051*X_Al_M1))*1e-10     #3+
    E_3 = (318.6 + 6.9*P/1e9 - 0.036*T)
    D_La_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_3*1e9*(0.5*R0_3*(s.R_La-R0_3)**2 + 1/3*(s.R_La-R0_3)**3))/(s.R_gas*T))
    D_Sm_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_3*1e9*(0.5*R0_3*(s.R_Sm-R0_3)**2 + 1/3*(s.R_Sm-R0_3)**3))/(s.R_gas*T))
    D_Eu_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_3*1e9*(0.5*R0_3*(s.R_Eu-R0_3)**2 + 1/3*(s.R_Eu-R0_3)**3))/(s.R_gas*T))
    D_Lu_Cpx = D_Na*np.exp((-4*np.pi*s.NA*E_3*1e9*(0.5*R0_3*(s.R_Lu-R0_3)**2 + 1/3*(s.R_Lu-R0_3)**3))/(s.R_gas*T))

    return D_U_Cpx, D_K_Cpx, D_Th_Cpx, D_Ce_Cpx, D_La_Cpx, D_Sm_Cpx, D_Eu_Cpx, D_Lu_Cpx


#####################################################################################
def calculate_local_Ds(s, i, P, T, F, V):
    """Local P-T-X dependent partition coefficients (partitioning_calc = 'yes').
    Stores the cpx and bulk Ds of time step i in s and updates min/max/mean.
    P: pressure in Pa, T: temperature in K, F: melt fraction, V: cell volume"""
#####################################################################################

    # Cpx/melt partition coefficients
    s.D_U_Cpx[i], s.D_K_Cpx[i], s.D_Th_Cpx[i], s.D_Ce_Cpx[i], s.D_La_Cpx[i], s.D_Sm_Cpx[i], s.D_Eu_Cpx[i], s.D_Lu_Cpx[i] = calculate_cpx_Ds(s, P, T)

    # Bulk partition coefficients
    s.D_U[i]  = calculate_bulk_D(s, s.D_U_Ol,  s.D_U_Opx,  s.D_U_Cpx[i],  s.D_U_Grt)
    s.D_K[i]  = calculate_bulk_D(s, s.D_K_Ol,  s.D_K_Opx,  s.D_K_Cpx[i],  s.D_K_Grt)
    s.D_Th[i] = calculate_bulk_D(s, s.D_Th_Ol, s.D_Th_Opx, s.D_Th_Cpx[i], s.D_Th_Grt)
    s.D_Ce[i] = calculate_bulk_D(s, s.D_Ce_Ol, s.D_Ce_Opx, s.D_Ce_Cpx[i], s.D_Ce_Grt)
    s.D_La[i] = calculate_bulk_D(s, s.D_La_Ol, s.D_La_Opx, s.D_La_Cpx[i], s.D_La_Grt)
    s.D_Sm[i] = calculate_bulk_D(s, s.D_Sm_Ol, s.D_Sm_Opx, s.D_Sm_Cpx[i], s.D_Sm_Grt)
    s.D_Eu[i] = calculate_bulk_D(s, s.D_Eu_Ol, s.D_Eu_Opx, s.D_Eu_Cpx[i], s.D_Eu_Grt)
    s.D_Lu[i] = calculate_bulk_D(s, s.D_Lu_Ol, s.D_Lu_Opx, s.D_Lu_Cpx[i], s.D_Lu_Grt)

    # min/max/mean for D_Cpx (K: only min)
    s.D_K_Cpx_min[i] = s.D_K_Cpx[i]
    update_min_max_mean(s.D_Th_Cpx, s.D_Th_Cpx_min, s.D_Th_Cpx_max, s.D_Th_Cpx_mean, i, F, V)
    update_min_max_mean(s.D_U_Cpx,  s.D_U_Cpx_min,  s.D_U_Cpx_max,  s.D_U_Cpx_mean,  i, F, V)
    update_min_max_mean(s.D_Ce_Cpx, s.D_Ce_Cpx_min, s.D_Ce_Cpx_max, s.D_Ce_Cpx_mean, i, F, V)
    update_min_max_mean(s.D_La_Cpx, s.D_La_Cpx_min, s.D_La_Cpx_max, s.D_La_Cpx_mean, i, F, V)
    update_min_max_mean(s.D_Sm_Cpx, s.D_Sm_Cpx_min, s.D_Sm_Cpx_max, s.D_Sm_Cpx_mean, i, F, V)
    update_min_max_mean(s.D_Eu_Cpx, s.D_Eu_Cpx_min, s.D_Eu_Cpx_max, s.D_Eu_Cpx_mean, i, F, V)
    update_min_max_mean(s.D_Lu_Cpx, s.D_Lu_Cpx_min, s.D_Lu_Cpx_max, s.D_Lu_Cpx_mean, i, F, V)

    # min/max/mean for D_bulk
    update_min_max_mean(s.D_U,  s.D_U_min,  s.D_U_max,  s.D_U_mean,  i, F, V)
    update_min_max_mean(s.D_K,  s.D_K_min,  s.D_K_max,  s.D_K_mean,  i, F, V)
    update_min_max_mean(s.D_Th, s.D_Th_min, s.D_Th_max, s.D_Th_mean, i, F, V)
    update_min_max_mean(s.D_Ce, s.D_Ce_min, s.D_Ce_max, s.D_Ce_mean, i, F, V)
    update_min_max_mean(s.D_La, s.D_La_min, s.D_La_max, s.D_La_mean, i, F, V)
    update_min_max_mean(s.D_Sm, s.D_Sm_min, s.D_Sm_max, s.D_Sm_mean, i, F, V)
    update_min_max_mean(s.D_Eu, s.D_Eu_min, s.D_Eu_max, s.D_Eu_mean, i, F, V)
    update_min_max_mean(s.D_Lu, s.D_Lu_min, s.D_Lu_max, s.D_Lu_mean, i, F, V)

    return s.D_U[i], s.D_K[i], s.D_Th[i], s.D_Ce[i], s.D_La[i], s.D_Sm[i], s.D_Eu[i], s.D_Lu[i]


#####################################################################################
def update_min_max_mean(D, D_min, D_max, D_mean, i, F, V):
    """Update min, max and melt-weighted sum (D*F*V) of a partition coefficient
    at time step i. The arrays are changed in place.
    Note: D_min is set to the current value at every melt cell, so it holds
    the value of the last cell (as in the original code)."""
#####################################################################################

    D_min[i] = D[i]
    if (D[i] < D_min[i]):
        D_min[i] = D[i]

    D_mean[i] = D_mean[i] + D[i]*F*V

    if (D[i] > D_max[i]):
        D_max[i] = D[i]

    return


#####################################################################################
def calculate_melt_concentration(Xm, D, F, V):
    """Contribution of one melt cell to the element amount in the melt
    (aggregated fractional melting)
    Xm: concentration in the mantle, D: bulk partition coefficient,
    F: melt fraction, V: cell volume"""
#####################################################################################

    X_liq = (Xm/F)*(1-(1-F)**(1/D))*F*V

    return X_liq


#####################################################################################
def add_melt_concentrations(s, i, F, V, D_U, D_K, D_Th, D_Ce, D_La, D_Sm, D_Eu, D_Lu):
    """Add HPE, H2O and REE of one melt cell to the melt at time step i
    (divided by Vmelt later in interior_evolution.py)"""
#####################################################################################

    s.X_U238_liq[i]  = s.X_U238_liq[i]  + calculate_melt_concentration(s.Xm_U238[i-1],  D_U,  F, V)
    s.X_U235_liq[i]  = s.X_U235_liq[i]  + calculate_melt_concentration(s.Xm_U235[i-1],  D_U,  F, V)
    s.X_K40_liq[i]   = s.X_K40_liq[i]   + calculate_melt_concentration(s.Xm_K40[i-1],   D_K,  F, V)
    s.X_Th232_liq[i] = s.X_Th232_liq[i] + calculate_melt_concentration(s.Xm_Th232[i-1], D_Th, F, V)
    s.X_H2O_liq[i]   = s.X_H2O_liq[i]   + calculate_melt_concentration(s.Xm_H2O[i-1],   D_Ce, F, V)  # H2O like Ce
    s.X_K_liq[i]     = s.X_K_liq[i]     + calculate_melt_concentration(s.Xm_K[i-1],     D_K,  F, V)
    s.X_La_liq[i]    = s.X_La_liq[i]    + calculate_melt_concentration(s.Xm_La[i-1],    D_La, F, V)
    s.X_Ce_liq[i]    = s.X_Ce_liq[i]    + calculate_melt_concentration(s.Xm_Ce[i-1],    D_Ce, F, V)
    s.X_Sm_liq[i]    = s.X_Sm_liq[i]    + calculate_melt_concentration(s.Xm_Sm[i-1],    D_Sm, F, V)
    s.X_Eu_liq[i]    = s.X_Eu_liq[i]    + calculate_melt_concentration(s.Xm_Eu[i-1],    D_Eu, F, V)
    s.X_Lu_liq[i]    = s.X_Lu_liq[i]    + calculate_melt_concentration(s.Xm_Lu[i-1],    D_Lu, F, V)

    return


#####################################################################################
def average_D_over_meltzone(s, i, Vmelt):
    """Melt-weighted mean partition coefficients over the melt zone at time step i"""
#####################################################################################

    s.D_U_Cpx_mean[i]  = s.D_U_mean[i]/Vmelt
    s.D_K_Cpx_mean[i]  = s.D_K_mean[i]/Vmelt
    s.D_Th_Cpx_mean[i] = s.D_Th_mean[i]/Vmelt
    s.D_Ce_Cpx_mean[i] = s.D_Ce_mean[i]/Vmelt
    s.D_La_Cpx_mean[i] = s.D_La_mean[i]/Vmelt
    s.D_Sm_Cpx_mean[i] = s.D_Sm_mean[i]/Vmelt
    s.D_Eu_Cpx_mean[i] = s.D_Eu_mean[i]/Vmelt
    s.D_Lu_Cpx_mean[i] = s.D_Lu_mean[i]/Vmelt

    s.D_U_mean[i]  = s.D_U_mean[i]/Vmelt
    s.D_K_mean[i]  = s.D_K_mean[i]/Vmelt
    s.D_Th_mean[i] = s.D_Th_mean[i]/Vmelt
    s.D_Ce_mean[i] = s.D_Ce_mean[i]/Vmelt
    s.D_La_mean[i] = s.D_La_mean[i]/Vmelt
    s.D_Sm_mean[i] = s.D_Sm_mean[i]/Vmelt
    s.D_Eu_mean[i] = s.D_Eu_mean[i]/Vmelt
    s.D_Lu_mean[i] = s.D_Lu_mean[i]/Vmelt

    return

              