import numpy as np
import matplotlib.pyplot as plt
import corner
import sys
import emcee
from matplotlib.lines import Line2D
import pyccl as ccl
from astropy.cosmology import Planck15
from scipy.interpolate import BSpline, make_interp_spline

h = Planck15.h
Omega_b = Planck15.Ob0
Omega_c = Planck15.Odm0
Omega_m = Planck15.Om0
n_s = Planck15.meta['n']
sigma8 = Planck15.meta['sigma8']
Neff=Planck15.Neff
z = (0.067 -0.01)/2
z_max= 0.067

cosmo_params = {'Omega_c': Omega_c, 'Omega_b': Omega_b, 'h': h, 'sigma8': sigma8, 'n_s': n_s, 'Neff': Neff}
cosmo = ccl.Cosmology(**cosmo_params)
HOD2pt = ccl.halos.Profile2ptHOD()
p_of_k_a_nonlin = cosmo.get_nonlin_power()
pk_linear = ccl.power.linear_power(cosmo, k=1e-3, a=1/(1+z), p_of_k_a='delta_matter:delta_matter')

nsteps = 10000 #int(sys.argv[1])
fdir = "/nvme1/scratch/anasir/data/"

fov = 20
npatch = 500
srms = [100, 250, 500]
discard_num = 2000

color = ["magenta", "grey", "orange", "cyan"]
# fig, ax = plt.subplots(3, 3, figsize=(15, 15), sharex=True, sharey=True)

# mean_all = np.zeros((len(srms), 3, 3, 15))
# oneh_all = np.zeros((len(srms), 3, 3, 15))
# twoh_all = np.zeros((len(srms), 3, 3, 15))
# ng_all = np.zeros((len(srms), 3, 3))
# bias_all = np.zeros((len(srms), 3, 3))

# mmin_all = np.zeros((len(srms), 3, 3))
# m1_all = np.zeros((len(srms), 3, 3))
# fc_all = np.zeros((len(srms), 3, 3))
# beta_all = np.zeros((len(srms), 3, 3))

# for kk in range(len(srms)):
#     for ii in range(3):
#         for jj in range(3):
#             # print(ii, jj)
#             filename = 'Data/acf_%isrms_%inpatch_landy_%i_%i.npz' %(srms[kk], npatch, ii, jj)
#             data_2 = np.load(filename)
#             r = data_2["r"]
#             xi = data_2["xi"]

#             dd_cov = np.loadtxt('Data/cov_hi_%inpatch_landy_%ifov_%iJySrms_300mpc_%i_%i.txt' %(npatch, fov, srms[kk], ii, jj), delimiter=',')


#             # IC measurements
#             ic = np.loadtxt('Data/IC_list_%isrms_%i_%i.csv' %(srms[kk], ii, jj), delimiter=',')

#             # shot noise measurements

#             shot_noise = 1 / len(np.load("Data/galHI_fov%i_srms%i_300mpc_%i_%i.npz" %(fov, srms[kk], ii, jj))["ra"])  # np.loadtxt('Data/shot_noise_list_%i_%i.csv' %(ii, jj), delimiter=',')

#             data = np.load("Data/hmodel_1halo_2halo_terms_%i_%i_%iSrms.npz" %(ii, jj, srms[kk]))

#             xip_low = data["xip_low"]
#             xip_mean = data["xip_mean"]
#             xip_high = data["xip_high"]
#             twohalo_low = data["twohalo_low"]
#             twohalo_mean = data["twohalo_mean"]
#             twohalo_high = data["twohalo_high"]
#             onehalo_low = data["onehalo_low"]
#             onehalo_mean = data["onehalo_mean"]
#             onehalo_high = data["onehalo_high"]

#             mean_all[kk, ii, jj] = xip_mean
#             oneh_all[kk, ii, jj] = onehalo_mean #- ic + shot_noise
#             twoh_all[kk, ii, jj] = twohalo_mean #- ic + shot_noise

#             ng_all[kk, ii, jj] = data["ng_mean"]
#             bias_all[kk, ii, jj] = data["bias_mean"]

#             mmin_all[kk, ii, jj] = data["mmin_mean"]
#             m1_all[kk, ii, jj] = data["m1_mean"]
#             fc_all[kk, ii, jj] = data["fc_mean"]
#             beta_all[kk, ii, jj] = data["beta_mean"]


#             # Plot fill only for points 3 onward
#             # ax[ii,jj].fill_between(r[:], xip_low[:], xip_high[:], color=color, alpha=0.3)

#             # Plot full halo model line
#             ax[ii,jj].errorbar(r, xi, yerr= np.sqrt(np.diag(dd_cov)), color=color[kk], linestyle='', label='ACF', marker="o")

#             ax[ii,jj].loglog(r, xip_mean, color=color[kk], lw=2, linestyle='-', label='Halo model')
#             #ax.loglog(r, onehalo_mean + twohalo_mean + 2*(- ic + shot_noise), color=color, lw=2, ls='-', label='1&2-halo term')

#             ax[ii,jj].loglog(r, onehalo_mean - ic + shot_noise, color=color[kk], lw=2, ls='dashdot', label='1-halo term')

#             ax[ii,jj].loglog(r, twohalo_mean - ic + shot_noise, color=color[kk], lw=2, ls='dashed', label='2-halo term')
#             ax[ii, jj].tick_params(axis='both', which='major', labelsize=25)

#             ax[ii, jj].set_ylim(1e-2, 2)

# fig.supxlabel(r"$\theta$ [degrees]", fontsize=35)
# fig.supylabel(r"w($\theta$)", fontsize=35)
# # ax[0,0].legend(fontsize=22)
# plt.tight_layout()
# fig.savefig("Figures/acf_1n2haloterm_all.pdf")

# np.savez("Data/hod_params", mmin_all = mmin_all, m1_all=m1_all, fc_all = fc_all, beta_all = beta_all)
# print(r)
# # plot in 1 plot
# fig, ax = plt.subplots(1, 1, figsize=(12, 8), sharex=True, sharey=True)


# for kk in range(len(srms)):
#     mean_ = np.mean(mean_all[kk], axis=(0,1))
#     stdmean_ = np.std(mean_all[kk], axis=(0,1))
#     ax.loglog(r, mean_, color=color[kk], lw=2, linestyle='-', label='Halo model')
#     ax.fill_between(r, mean_ - stdmean_, mean_ + stdmean_, color=color[kk], alpha=0.3)

#     oneh_ = np.mean(oneh_all[kk], axis=(0,1))
#     stdoneh_ = np.std(oneh_all[kk], axis=(0,1))
#     ax.loglog(r, oneh_, color=color[kk], lw=2, linestyle='dashdot', label='1-halo term')
#     ax.fill_between(r, oneh_ - stdoneh_, oneh_ + stdoneh_, color=color[kk], alpha=0.3)

#     twoh_ = np.mean(twoh_all[kk], axis=(0,1))
#     stdtwoh_ = np.std(twoh_all[kk], axis=(0,1))
#     ax.loglog(r, twoh_, color=color[kk], lw=2, linestyle='dashed', label='2-halo term')
#     ax.fill_between(r, twoh_ - stdtwoh_, twoh_ + stdtwoh_, color=color[kk], alpha=0.3)

# # ax1[1].errorbar(2.4e3, 0.875, yerr= 0.022, marker="D", color="r", label ="ALFALFA")

# custom_lines = [Line2D([0], [0], color="k", lw=2),
#                 Line2D([0], [0], color="k", lw=2, ls="dashdot"),
#                 Line2D([0], [0], color="k", lw=2, ls="dashed"),
#                 Line2D([0], [0], color=color[0], lw=2),
#                 Line2D([0], [0], color=color[1], lw=2),
#                 Line2D([0], [0], color=color[2], lw=2)]
#                 # Line2D([0], [0], color=color[3], lw=2)]

# ax.legend(custom_lines, ["Halo model", "1-halo term", "2-halo term", r'100 $\mu$Jy', r'250 $\mu$Jy', r'500 $\mu$Jy'], fontsize=14, ncol=2)

# ax.tick_params(axis='both', which='major', labelsize=14, width=1.5, size=8)
# ax.tick_params(axis='both', which='minor', labelsize=14, width=1.5, size=5)
# ax.set_ylim(1e-2, 2)
# ax.set_xlim(r.min(), r.max())

# fig.supxlabel(r"$\theta$ [degrees]", fontsize=16)
# fig.supylabel(r"w($\theta$)", fontsize=16)
# # ax[0,0].legend(fontsize=22)
# plt.tight_layout()
# fig.savefig("Figures/1n2haloterm_all.pdf")


# fig, ax = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
# fig1, ax1 = plt.subplots(1, 3, figsize=(12, 5), sharey=True)

# k = np.logspace(-4, 1, 100)
# pk_all = np.zeros((len(srms), 3, 3, len(k)))
# pk_linear = ccl.power.linear_power(cosmo, k=k, a=1/(1+z), p_of_k_a='delta_matter:delta_matter')

# biaskflat_all= np.zeros((len(srms), 3, 3, 1))

# def process_cosmos_data(fits_path, survey_area_deg2, cosmo, zint, num_bins):
    
#     # # Load FITS data
#     # with fits.open(fits_path) as hdu_list:
#     table_data = np.load(fits_path) #Table(hdu_list[1].data)
        
#     # keep only galaxies with 2.75 <= z <= 5.2
#     # z_galaxies = table_data['ZPhot']
#     # cut_mask = (z_galaxies >= 2.75) & (z_galaxies <= 5.2)
#     # table_data = table_data[cut_mask]

#     z_galaxies = table_data['zred']
    
#     # z bins maximum value
#     zfin = z_max
#     z_bins = np.linspace(zint, zfin, num_bins, endpoint=True)
#     z_bin_centers = (z_bins[:-1] + z_bins[1:]) / 2

#     # Convert survey area from square degrees to steradians
#     survey_area_sr = survey_area_deg2 * (np.pi / 180)**2

#     # compute comoving volume within a redshift bin
#     def comoving_volume_bin(cosmo, z_min, z_max, survey_area_sr):
#         chi_min = ccl.comoving_radial_distance(cosmo, 1 / (1 + z_min))
#         chi_max = ccl.comoving_radial_distance(cosmo, 1 / (1 + z_max))
#         volume = 1/3 * (chi_max**3 - chi_min**3) * survey_area_sr
#         return volume

#     # Calculate comoving volume for each bin
#     comoving_volumes = [comoving_volume_bin(cosmo, z_bins[i], z_bins[i+1], survey_area_sr)
#                         for i in range(len(z_bins) - 1)]

#     # Bin galaxies
#     galaxy_counts, _ = np.histogram(z_galaxies, bins=z_bins)

#     # number density
#     number_density = galaxy_counts / comoving_volumes

#     return number_density, z_bin_centers, z_bins

# for kk in range(len(srms)):
#     for ii in range(3):
#         for jj in range(3):
#             ax[kk].plot(k, pk_linear, "k--")
#             ax[kk].plot(k, p_of_k_a_nonlin(k, 1/(1+z)), "r-.")
#             file_name = "Data/galHI_fov%i_srms%i_%impc_%i_%i.npz" %(fov, srms[kk], 300, ii, jj)   #z=3 sample
#             survey_area = (fov)**2         # sq degree
#             z_int = 1e-2        
#             num_z_bins = 50
            
#             number_density, z_centers, z_bins = process_cosmos_data(file_name, survey_area, cosmo, z_int, num_z_bins)

#             a_arr = np.linspace(1/(1+max(z_bins)), 1/(1+min(z_bins)), 320, endpoint=True)
            
#             hmd_200m = ccl.halos.MassDef200m
            
#             cM = ccl.halos.concentration.bhattacharya13.ConcentrationBhattacharya13(mass_def=hmd_200m)
#             nM = ccl.halos.MassFuncTinker08(mass_def=hmd_200m)
#             bM = ccl.halos.HaloBiasTinker10(mass_def=hmd_200m)
#             hmc = ccl.halos.HMCalculator(mass_function=nM, halo_bias=bM, mass_def=hmd_200m)
            
#             # Create the number count tracer
#             nc_tracer = ccl.tracers.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z_centers, number_density), bias=(z_bins, np.ones_like(z_bins)))
            
            
#             hod_manual = ccl.halos.HaloProfileHOD(mass_def=hmd_200m, concentration=cM, 
#                                                   log10Mmin_0= mmin_all[kk, ii, jj],
#                                                   siglnM_0=0.2,
#                                                   log10M0_0=0.5+mmin_all[kk, ii, jj],
#                                                   log10M1_0= m1_all[kk, ii, jj],
#                                                   alpha_0= 1, #alpha_0,
#                                                   fc_0=fc_all[kk, ii, jj],
#                                                   bg_0=beta_all[kk, ii, jj],
#                                                   bmax_0=1.0, 
#                                                   a_pivot=1.0, ns_independent=False, is_number_counts=True)

#             pk_ggf_manual = ccl.halos.halomod_Pk2D(cosmo, hmc, hod_manual, a_arr=a_arr, prof_2pt=HOD2pt, get_1h=True, get_2h=True)

#             pk_all[kk, ii, jj] = pk_ggf_manual(k, 1/(1+z))
#             biaskflat_all[kk, ii, jj] = np.sqrt(pk_ggf_manual(1e-2, 1/(1+z))/ ccl.power.linear_power(cosmo, k=1e-2, a=1/(1+z), p_of_k_a='delta_matter:delta_matter'))


#             ax[kk].plot(k, pk_ggf_manual(k, 1/(1+z)), color=color[kk]) #label="Pk_ggf %i" %srms[jj])
#             ax1[kk].plot(k, pk_ggf_manual(k, 1/(1+z))/ pk_linear, "--", color=color[kk]) #label="Pk_ggf %i" %srms[jj])
#             # ax1[1, kk].plot(k, pk_ggf_manual(k, 1/(1+z))/ p_of_k_a_nonlin(k, 1/(1+z)), "-.", color=color[kk]) #label="Pk_ggf %i" %srms[jj])

#             ax[kk].set_title(r"%i $\mu$Jy" %srms[kk])
#             ax1[kk].set_title(r"%i $\mu$Jy" %srms[kk])
    
#     ax1[kk].plot(k, np.mean(pk_all[kk], axis=(0,1))/pk_linear, "k-")
#     # ax1[1, kk].plot(k, np.mean(pk_all[kk], axis=(0,1))/pk_linear, "k-") 


#     ax[kk].set_xscale("log")
#     ax[kk].set_yscale("log")
#     ax1[kk].set_xscale("log")
#     ax1[kk].set_ylim(0.3, 0.8)
#     # ax1[1,kk].set_xscale("log")


# custom_lines = [Line2D([0], [0], color="k", lw=2, ls="dashdot"),
#                 Line2D([0], [0], color="k", lw=2, ls="dashed")]

# ax[0].legend(custom_lines, ["P_lin", "P_nonlin"])
# # ax1[0].legend(custom_lines, ["P_lin", "P_nonlin"], fontsize=14, ncol=2)

# fig.supxlabel("k")
# fig.supylabel("P(k)")

# fig.savefig("Pks")

# fig1.supxlabel("k")
# fig1.supylabel("P(k)/P_lin")

# fig1.savefig("Pks_ratio")

ngobs_all = np.zeros((len(srms),3,3))
for kk in range(len(srms)):
    for ii in range(3):
        for jj in range(3):
            ngobs_all[kk, ii, jj] = np.load("Data/galHI_fov%i_srms%i_%impc_%i_%i.npz" %(fov, srms[kk], 300, ii, jj))["n_g"]

fig2, ax2 = plt.subplots(1, 1, figsize=(12, 6))#, sharex=True, sharey=True)
fig3, ax3 = plt.subplots(1, 1, figsize=(12, 6))#, sharex=True, sharey=True)

bz_all = np.array([[0.614, 0.614, 0.614, 0.614, 0.614,
        0.614, 0.614, 0.614, 0.614        ],
       [0.74904108, 0.74915344, 0.7441283 , 0.73915617, 0.73282397,
        0.73489723, 0.74353435, 0.75120829, 0.75595373],
       [0.79599011, 0.79599011, 0.79599011, 0.79599011, 0.79599011,
        0.79599011, 0.79599011, 0.79712159, 0.79808252],
       [0.85062107, 0.85062107, 0.85062107, 0.85062107, 0.85062107,
        0.85062107, 0.85062107, 0.85045512, 0.85021291]])

dndz_all = np.array([[0.14275861, 0.10932383, 0.12690393, 0.12411632, 0.13259592,
        0.1237207 , 0.04557379, 0.03874895, 0.02924256],
       [0.05723631, 0.05448486, 0.05316962, 0.05311561, 0.05048557,
        0.04729158, 0.04176085, 0.03832041, 0.03587104],
       [0.04785692, 0.04785692, 0.04785692, 0.04785692, 0.04785692,
        0.04785692, 0.04785692, 0.04373118, 0.03876415],
       [0.01629344, 0.01629344, 0.01629344, 0.01629344, 0.01629344,
        0.01629344, 0.01628413, 0.01618579, 0.01606334]])

bz_label = [r"S$^3$-SAX", r"GAEA", "TNG100", "TNG300"]

col = ["b", "orange", "magenta", "c"]
ls = [ '--',':', '-.', '--',':', "-.", '--']
lw = [1.5, 2, 1.5, 1.5, 2, 1.5, 1]
marker = ["^", "v", "<", ">"]

srms_sim = np.array([  0,   1,   5,  10,  30,  50, 100, 150, 200])
srms_ext = np.array([200, 250, 300, 350, 400, 450, 500, 550, 600])

ax3.errorbar(srms, np.mean(ng_all, axis=(1,2)) * 1e3, yerr= np.std(ng_all * 1e3, axis=(1,2)) , marker="o", color="k", label="HOD Model-TNG300")
ax3.errorbar(np.array(srms)+0.1, np.mean(ngobs_all, axis=(1,2)) * 1e3, yerr= np.std(ngobs_all * 1e3, axis=(1,2)) , marker="D", color="r", label="Observed-TNG300")

ax2.errorbar(srms, np.mean(biaskflat_all, axis=(1,2,3)), yerr= np.std(biaskflat_all, axis=(1,2,3)), marker="o", color="k", label="HOD Model-TNG300")

ax2.fill_between([  0,   1,   5,  10,  30,  50, 100, 150, 200, 500, 600], np.ones(11) * 0.875 - 0.022, np.ones(11) *  0.875 + 0.022,color="grey", alpha=0.5, label="ALFALFA")

for ii in range(4):
    ax2.plot(srms_sim, bz_all[ii], label=bz_label[ii], color=col[ii], marker=marker[ii])
    ax3.plot(srms_sim, dndz_all[ii] *1e3, label=bz_label[ii], color=col[ii], marker=marker[ii])

    if ii == 1: 
        interp = make_interp_spline(srms_sim, bz_all[ii], k=1)
        ax2.plot(srms_ext, interp(srms_ext), color=col[ii], ls=":", label="k=1")

        interp = make_interp_spline(srms_sim, bz_all[ii], k=2)
        ax2.plot(srms_ext, interp(srms_ext), color=col[ii], ls="-.", label="k=2")

        interp = make_interp_spline(srms_sim, bz_all[ii], k=3)
        ax2.plot(srms_ext, interp(srms_ext), color=col[ii], ls="--", label="k=3")
    else:
        interp = make_interp_spline(srms_sim, bz_all[ii], k=2)
        ax2.plot(srms_ext, interp(srms_ext), color=col[ii], ls="--")        

ax2.set_xlim(0, 600)
ax2.set_ylim(0.5, 1)

fig3.supylabel(r"$n_{\rm gal}$ [10$^{-3}$ Mpc$^{-3}$]", fontsize=16)

fig2.supylabel(r"$b_{\rm gal}$", fontsize=18)

ax2.legend(fontsize=14, ncol=3, loc="upper right")
ax3.legend(fontsize=14)
# ax2[0].tick_params(axis='both', which='major', labelsize=14)
ax2.tick_params(axis='both', which='major', labelsize=14)
fig2.supxlabel(r"$S_{\rm rms}$ [$\mu$Jy]", fontsize=18)
plt.tight_layout()
fig2.savefig("Figures/bias.pdf")

ax3.tick_params(axis='both', which='major', labelsize=14)
fig3.supxlabel(r"$S_{\rm rms}$ [$\mu$Jy]", fontsize=18)
plt.tight_layout()
fig3.savefig("Figures/ngal.pdf")


