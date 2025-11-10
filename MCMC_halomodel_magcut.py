# Keep M1, M0, alpha, fc, bg as free parameters, and isave 1halo, 2halo terms, gal_bias in blob, z=5

import numpy as np
import pyccl as ccl
from pyccl import lib, physical_constants
import pandas as pd
import matplotlib.cm as cm
from astropy.io import fits
from scipy.special import erf
from astropy.table import Table

from wigner import wigner_dl
from scipy.interpolate import interp1d
from astropy.cosmology import Planck18

def basic_Muv(mapp, redshift):
    cosmo_=Planck18
    lumDistpc = cosmo_.luminosity_distance(redshift)*(1e6)
    lumDistpc = lumDistpc.value
    distanceRatio = lumDistpc/10.0
    Mest = -5.0*np.log10(distanceRatio) + mapp + 2.5*np.log10(1.0+redshift)
    return Mest

def process_cosmos_data(fits_path, survey_area_deg2, cosmo, zint, num_bins):
    
    # Load FITS data
    with fits.open(fits_path) as hdu_list:
        table_data = Table(hdu_list[1].data)

    # keep only galaxies with 2.75 <= z <= 5.2
    z_galaxies = table_data['ZPhot']
    cut_mask = (z_galaxies >= 2.75) & (z_galaxies <= 5.2)
    table_data = table_data[cut_mask]

    z_galaxies = table_data['ZPhot']

    # apply magnitude cut
    apparent_magnitudes = table_data['AppMag']
    redshifts = table_data['ZPhot']

    abs_mag = basic_Muv(apparent_magnitudes, redshifts)
        
    # Add the absolute magnitude as a new column to the table
    table_data['AbsMag'] = abs_mag
    
    #Apply cut: keep only galaxies with AbsMag <= -20
    abmag_galaxies = table_data['AbsMag']
    cut_mask = abmag_galaxies <= -20.0
    table_data = table_data[cut_mask]

    z_galaxies = table_data['ZPhot']
    
    # z bins maximum value
    zfin = 3.5
    z_bins = np.linspace(zint, zfin, num_bins, endpoint=True)
    z_bin_centers = (z_bins[:-1] + z_bins[1:]) / 2

    # Convert survey area from square degrees to steradians
    survey_area_sr = survey_area_deg2 * (np.pi / 180)**2

    # Function to compute comoving volume within a redshift bin
    def comoving_volume_bin(cosmo, z_min, z_max, survey_area_sr):
        chi_min = ccl.comoving_radial_distance(cosmo, 1 / (1 + z_min))
        chi_max = ccl.comoving_radial_distance(cosmo, 1 / (1 + z_max))
        volume = 1/3 * (chi_max**3 - chi_min**3) * survey_area_sr
        return volume

    # Calculate comoving volume for each bin
    comoving_volumes = [comoving_volume_bin(cosmo, z_bins[i], z_bins[i+1], survey_area_sr)
                        for i in range(len(z_bins) - 1)]

    # Bin galaxies
    galaxy_counts, _ = np.histogram(z_galaxies, bins=z_bins)

    # Compute number density
    number_density = galaxy_counts / comoving_volumes

    return number_density, z_bin_centers, z_bins

def create_number_count_tracer(cosmo):
    
    file_name = 'Z5_COSMOS_FinalSample.fits'
    survey_area = 1.51          # sq degree
    z_int = 2.75          
    num_z_bins = 20
    
    number_density, z_centers, z_bins = process_cosmos_data(file_name, survey_area, cosmo, z_int, num_z_bins)

    # Definitions for cosmological components
    a_arr = np.linspace(1/(1+max(z_bins)), 1/(1+min(z_bins)), 320, endpoint=True)
    
    # Can have different definition
    
    hmd_200m = ccl.halos.MassDef200m
    
    cM = ccl.halos.concentration.bhattacharya13.ConcentrationBhattacharya13(mass_def=hmd_200m)
    nM = ccl.halos.MassFuncTinker08(mass_def=hmd_200m)
    bM = ccl.halos.HaloBiasTinker10(mass_def=hmd_200m)
    #didn't used this one
    pM = ccl.halos.HaloProfileNFW(mass_def=hmd_200m, concentration=cM, fourier_analytic=True)
    hmc = ccl.halos.HMCalculator(mass_function=nM, halo_bias=bM, mass_def=hmd_200m)
    
    # Create the number count tracer
    nc_tracer = ccl.tracers.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z_centers, number_density), bias=(z_bins, np.ones_like(z_bins)))
    
    return nc_tracer,hmd_200m,cM,hmc,a_arr
    
def wigD_correlation(cosmo, l_arr,
                     tracer1, tracer2,
                     corr, theta,
                     p_of_k_a=None,
                     pm=1,
                     sampling=1e5,
                     show_prog=True):

    # set spin values based on correlation type provided
    if corr == 'NG':
        sa = 0
        sb = 2
    elif corr == 'GG':
        sa = 2
        sb = 2
    elif corr == 'NN':
        sa = 0
        sb = 0
    else:
        raise ValueError('Not a valid correlation type')
    # define a larger ell array for wigner matrix
    lmin = int(l_arr.min())
    lmax = int(lmin + sampling)
    ell_arr_sample = np.unique(np.geomspace(lmin, lmax, 1024).astype(int))
    # recompute angular cl
    Cl_sample = ccl.angular_cl(cosmo, tracer1, tracer2, ell_arr_sample, p_of_k_a=p_of_k_a)
    # interpolate to get high density array
    ell_arr  = np.arange(lmin, lmax)
    Cl_intp = interp1d(ell_arr_sample, Cl_sample)

    # loop over theta values and calculate xi at each
    xi = np.zeros_like(theta)
    for th in range(len(theta)):
        # get wigner-d matrix for given theta
        d_ell = wigner_dl(lmin, lmax, sa, sb, theta[th]/180*np.pi)
        # compute xi value for given theta by summing over ell values
        xi_temp = 0
        prefactor = (2*ell_arr + 1)/(4*np.pi)
        C_ab_l = pm**(sb) * Cl_intp(ell_arr)
        xi_temp += np.sum(prefactor * C_ab_l * d_ell[:-1])
        # record result to array
        xi[th] = xi_temp

    return xi

def comoving_volume_element(cosmo, a):

    Dm = ccl.comoving_angular_distance(cosmo, a)
    Ez = ccl.h_over_h0(cosmo, a)
    Dh = physical_constants.CLIGHT_HMPC / cosmo["h"]
    return Dh * Dm**2 / (Ez * a**2)

    
def calculate_hod_correlations(theta_arcsec, cosmo_params, HOD_params):
    
    z_min=2.75
    z_max=3.5 
    
    z = 3.125
    
    ell = np.arange(1, 7e5+1)     # Angular wavenumbers

    theta_deg = theta_arcsec/3600
    
    cosmo = ccl.Cosmology(**cosmo_params)

    HOD2pt = ccl.halos.Profile2ptHOD()
   
    #calculate a n_tracer in here
    nc_tracer, hmd_200m, cM, hmc,a_arr = create_number_count_tracer(cosmo)
    
    # Unpack HOD parameters
    log10Mmin_0, log10M1_0, alpha_0, fc_0, bg_0 = HOD_params

    # Define the HOD profile
    hod_manual = ccl.halos.HaloProfileHOD(mass_def=hmd_200m, concentration=cM, 
                                          log10Mmin_0=log10Mmin_0,
                                          siglnM_0=0.2,
                                          log10M0_0=0.5+log10Mmin_0,
                                          log10M1_0=log10M1_0, 
                                          alpha_0=alpha_0,
                                          fc_0=fc_0, 
                                          bg_0=bg_0,
                                          bmax_0=1.0, 
                                          a_pivot=1.0, ns_independent=False, is_number_counts=True)
    
    a_arr_1 = np.linspace(1/(1+z_max),1/(1+z_min), 100)
    
    # mean galaxy number densities of the model
    n_g = [hod_manual.get_normalization(cosmo, i, hmc=hmc) for i in a_arr_1]
    
    # comoving colume element in Mpc^3
    dV = comoving_volume_element(cosmo, a_arr_1)
    
    # weighted average
    n_g_theor = np.sum(dV*n_g)/np.sum(dV)
    
    # Calculate power spectra
    pk_ggf_manual = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, get_1h=True, get_2h=True)
    pk_ggf_manual_1halo = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, get_1h=True,get_2h=False)
    pk_ggf_manual_2halo = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, get_1h=False,get_2h=True)

    p_of_k_a_nonlin = cosmo.get_nonlin_power()  

    # Calculate non-linear power spectra
    #pk_ggf_manual = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, p_of_k_a=p_of_k_a_nonlin, get_1h=True, get_2h=True)
    
    #pk_ggf_manual_1halo = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, p_of_k_a=p_of_k_a_nonlin, get_1h=True,get_2h=False)
    #pk_ggf_manual_2halo = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, p_of_k_a=p_of_k_a_nonlin, get_1h=False,get_2h=True)

    
    # Calculate correlation functions
    xip_wig_NN = wigD_correlation(cosmo, ell, nc_tracer, nc_tracer, 'NN', theta_deg, p_of_k_a=pk_ggf_manual, sampling=4e6)
    
    # 1-halo term
    xip_wig_NN_1halo = wigD_correlation(cosmo, ell, nc_tracer, nc_tracer, 'NN', theta_deg,
                              p_of_k_a=pk_ggf_manual_1halo, sampling=4e6)
    # 2-halo term
    xip_wig_NN_2halo = wigD_correlation(cosmo, ell, nc_tracer, nc_tracer, 'NN', theta_deg,
                              p_of_k_a=pk_ggf_manual_2halo, sampling=4e6)
    
    # (not Pk2D object) P_full
    #pk_gg_full = ccl.halos.halomod_power_spectrum(cosmo, hmc, k=1e-3, a=1/(1+z), prof=hod_manual, get_1h=False)
    
    # the linear matter power spectrum
    #pk_linear = ccl.power.linear_power(cosmo, k=1e-3, a=1/(1+z), p_of_k_a='delta_matter:delta_matter')
    
    # galaxy bias^2 = P_full/P_lin
    #gal_bias = np.sqrt(pk_gg_full/pk_linear)
    
    # non-linear galaxy bias
    gal_bias = np.sqrt(pk_ggf_manual(1e-3, 1/(1+z))/p_of_k_a_nonlin(1e-3, 1/(1+z)))
    
    return xip_wig_NN, nc_tracer, n_g_theor, xip_wig_NN_1halo, xip_wig_NN_2halo, gal_bias

def calculate_ng(theta, ang_arcsec, cosmo_params):
    
    cosmo = ccl.Cosmology(**cosmo_params)
    
    #calculate a n_tracer in here
    nc_tracer, hmd_200m, cM, hmc, a_arr = create_number_count_tracer(cosmo)
    
    # Unpack HOD parameters
    log10Mmin_0, log10M1_0, alpha_0, fc_0, bg_0 = theta

    # Define the HOD profile
    hod_manual = ccl.halos.HaloProfileHOD(mass_def=hmd_200m, concentration=cM, 
                                          log10Mmin_0=log10Mmin_0,
                                          siglnM_0=0.2,
                                          log10M0_0=0.5+log10Mmin_0,
                                          log10M1_0=log10M1_0, 
                                          alpha_0=alpha_0,
                                          fc_0=fc_0, 
                                          bg_0=bg_0,
                                          bmax_0=1.0, 
                                          a_pivot=1.0, ns_independent=False, is_number_counts=True)

    z_min=2.75
    z_max=3.5 
    
    a_arr_1 = np.linspace(1/(1+z_max),1/(1+z_min), 100)
    
    # mean galaxy number densities of the model
    n_g = [hod_manual.get_normalization(cosmo, i, hmc=hmc) for i in a_arr_1]
    
    # comoving colume element in Mpc^3
    dV = comoving_volume_element(cosmo, a_arr_1)
    
    # weighted average
    n_g_theor = np.sum(dV*n_g)/np.sum(dV)
    
    return n_g_theor
    

def log_prior(theta):
    # The final prior
    
    log10Mmin_0, log10M1_0, alpha_0, fc_0, bg_0 = theta

    if 0.0 < log10Mmin_0 < 15.0 and \
        0.0 < log10M1_0 < 17.0 and log10M1_0 > log10Mmin_0 and \
        0.0 <= alpha_0 and 0.0 <= bg_0 <= 4.0 and 0.0 <= fc_0 <=1.0:
        return 0.0
    
    return -np.inf


def log_likelihood(theta, ang_arcsec, data, inv_cov, shot_noise, ic, start_pt=0):
    
    HOD_params = (theta[0], theta[1], theta[2], theta[3], theta[4])

    xip_all, nc_tracer, n_g, M_1halo, M_2halo, gal_bias = calculate_hod_correlations(ang_arcsec,cosmo_params, HOD_params)
        
    M = np.array(xip_all)   # the total halo model
    
    D = np.array(data)[start_pt:]   # data of xi in an np array

    #(measured ACF) - (theory ACF + 1/N - IC)
    M = M + (shot_noise - ic)

    model = M[start_pt:]

    cov = np.linalg.inv(inv_cov)[start_pt:, start_pt:]
    cov_inv = np.linalg.inv(cov)

    chi_square_full = (D - model).T @ cov_inv @ (D - model)

    
    return -0.5 * chi_square_full, M, n_g, M_1halo, M_2halo, gal_bias


def log_probability(theta, ang_arcsec, data, inv_cov, shot_noise, ic,start_pt=0):

    lp = log_prior(theta)
    if not np.isfinite(lp):
        
        M_empty = np.zeros_like(ang_arcsec)
        blob = M_empty.copy()
        blob = np.append(blob, M_empty)
        blob = np.append(blob, M_empty)
        blob = np.append(blob, 0)
        blob = np.append(blob, 0)
        
        return -np.inf, blob

    # the likelihood
    log_like, M, n_g_theoretical, M_1halo, M_2halo, gal_bias= log_likelihood(theta, ang_arcsec, data, inv_cov, shot_noise, ic,start_pt=start_pt)
    
    # true value from survey data
    n_g_observe = 0.000698   # N per Mpc^3   for magcut sampple
    
    # error in the number density.
    sigma_log_ng = 0.1*np.log(n_g_observe)
    
    # calculate chi-square for the galaxy number density
    chi_square_ng = (np.log(n_g_observe)-np.log(n_g_theoretical))**2/sigma_log_ng**2
    
    log_like2 = -0.5 * chi_square_ng
    
    blob = M
    blob = np.append(blob, M_2halo)
    blob = np.append(blob, M_1halo)
    blob = np.append(blob, n_g_theoretical)
    blob = np.append(blob, gal_bias)

    return lp + log_like + log_like2, blob  

    
# Define initial halo model parameters
log10Mmin_0 = 10.6
#siglnM_0 = 0.2 * np.sqrt(2)
#log10M0_0 = 10.50
log10M1_0 = 12.6
alpha_0 = 1.0
fc_0 = 0.4
bg_0 = 0.5
#bmax_0 = 1.0
#a_pivot = 1.0

h = Planck18.h
Omega_b = Planck18.Ob0
Omega_c = Planck18.Odm0
Omega_m = Planck18.Om0
n_s = Planck18.meta['n']
sigma8 = Planck18.meta['sigma8']
Neff=Planck18.Neff

cosmo_params = {'Omega_c': Omega_c, 'Omega_b': Omega_b, 'h': h, 'sigma8': sigma8, 'n_s': n_s, 'Neff': Neff}

theta_0 = log10Mmin_0, log10M1_0, alpha_0, fc_0, bg_0

# measurements from TreeCorr
csv_filename = 'acf_z3_magcut-20_300npatch.csv'
data_2 = pd.read_csv(csv_filename)
theta_arcsec = np.array(data_2.r)

dd_cov = np.loadtxt('cov_cosmos_z3_300npatch_landy_magcut.csv', delimiter=',')
C = np.array(dd_cov)  # covariance 
C_inv = np.linalg.inv(C) 
    
# IC measurements
ic = np.loadtxt('z3_IC_list_magcut.csv', delimiter=',')

# shot noise measurements
shot_noise = np.loadtxt('z3_shot_noise_list_magcut.csv', delimiter=',')
