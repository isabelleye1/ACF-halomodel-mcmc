import numpy as np
import matplotlib.pyplot as plt
import corner
import sys
import emcee

ii = int(sys.argv[1])
jj = int(sys.argv[2])

nsteps = 10000 #int(sys.argv[3])

discard_num = 2000 #int(sys.argv[4])
fdir = "/nvme1/scratch/anasir/data/"

box = 1
fov = [29, 20][box]
npatch = 500
Srms = [100]#, 250, 500, 1000] #100
boxsize = [100, 300][box]


for kk in range(len(Srms)):
    print(kk)
    srms = Srms[kk]
    fbend = "/nvme1/scratch/anasir/data/output_%i_%i_%insteps_%iSrms.h5" %(ii,jj,nsteps, srms)
    print(fbend)
    reader = emcee.backends.HDFBackend(fbend, read_only=True)

    samples = reader.get_chain()
    flat_samples = reader.get_chain(flat=True, discard= discard_num)

    labels = [r"log$_{10}M_{\rm min}$", r"log$_{10}M_1$", r"$f_c$", r"$\beta_g$"] #"alpha_0", "fc_0", "bg_0"]

    # ndim = 4

    # fig, axes = plt.subplots(ndim, figsize=(10, 8), sharex=True)
    # for i in range(ndim):
    #     ax = axes[i]
    #     ax.plot(samples[:, :, i], alpha=0.3)
    #     ax.set_xlim(0, len(samples))
    #     ax.set_ylabel(labels[i], fontsize=14)
    #     ax.yaxis.set_label_coords(-0.1, 0.5)

    # axes[-1].set_xlabel("step number", fontsize=14)
    # plt.tight_layout()
    # plt.savefig("Figures/trace_plot_%i_%i" %(ii, jj))

    fig = corner.corner(
        flat_samples, labels=labels,
    	quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        label_kwargs={"fontsize": 14},
        title_kwargs={"fontsize": 14},
    )

    fig.savefig("Figures/corner_plot_%i_%i.pdf" %(ii, jj))

    # raise SystemExit

    # fbend = "/nvme1/scratch/anasir/data/output_%i_%i_%insteps.h5" %(ii,jj,nsteps)
    # reader = emcee.backends.HDFBackend(fbend)

    log_prob_samples = reader.get_log_prob(discard=discard_num)
    # print(np.shape(log_prob_samples))
    # plt.figure()
    # plt.plot(log_prob_samples)
    # plt.xlabel("Steps")
    # plt.ylabel("log(probability)")

    # plt.savefig("Figures/logprob_%i_%i" %(ii, jj))

    blobs = reader.get_blobs(discard=discard_num)

    filename = 'Data/acf_%isrms_%inpatch_landy_%i_%i.npz' %(srms, npatch, ii, jj)
    data_2 = np.load(filename)
    r = data_2["r"]
    xi = data_2["xi"]

    dd_cov = np.loadtxt('Data/cov_hi_%inpatch_landy_%ifov_%iJySrms_%impc_%i_%i.txt' %(npatch, fov, srms, boxsize, ii, jj), delimiter=',')


    # IC measurements
    ic = np.loadtxt('Data/IC_list_%isrms_%i_%i.csv' %(srms, ii, jj), delimiter=',')

    # shot noise measurements

    shot_noise = 1 / len(np.load("Data/galHI_fov%i_srms%i_%impc_%i_%i.npz" %(fov, srms, boxsize, ii, jj))["ra"])  # np.loadtxt('Data/shot_noise_list_%i_%i.csv' %(ii, jj), delimiter=',')

    xip_low, xip_mean, xip_high = np.percentile(blobs[:, :, :len(r)], [16, 50, 84], axis=(0, 1))
     
    twohalo_low, twohalo_mean, twohalo_high = np.percentile(blobs[:, :, len(r):int(2*len(r))], [16, 50, 84], axis=(0, 1))
     
    onehalo_low, onehalo_mean, onehalo_high = np.percentile(blobs[:, :, int(2*len(r)):int(3*len(r))], [16, 50, 84], axis=(0, 1))

    # also save the percentiles for ngal_theor and bias
    ng_low, ng_mean, ng_high = np.percentile(blobs[:, :, int(3*len(r))], [16, 50, 84], axis=(0, 1))
    bias_low, bias_mean, bias_high = np.percentile(blobs[:, :, -1], [16, 50, 84], axis=(0, 1))

    # also save the percentiles for hod params
    mmin_low, mmin_mean, mmin_high = np.percentile(flat_samples[:, 0], [16, 50, 84])
    m1_low, m1_mean, m1_high = np.percentile(flat_samples[:, 1], [16, 50, 84])  
    fc_low, fc_mean, fc_high = np.percentile(flat_samples[:, 2], [16, 50, 84]) 
    beta_low, beta_mean, beta_high = np.percentile(flat_samples[:, 3], [16, 50, 84]) 

    np.savez("Data/hmodel_1halo_2halo_terms_%i_%i_%iSrms" %(ii, jj, srms), xip_low = xip_low, xip_mean = xip_mean, xip_high = xip_high, twohalo_low = twohalo_low,
     twohalo_mean = twohalo_mean, twohalo_high = twohalo_high, onehalo_low = onehalo_low, onehalo_mean = onehalo_mean, onehalo_high = onehalo_high,
     ng_low = ng_low, ng_mean = ng_mean, ng_high = ng_high, bias_low = bias_low, bias_mean = bias_mean, bias_high = bias_high,
     mmin_low = mmin_low, mmin_mean = mmin_mean, mmin_high = mmin_high, m1_low = m1_low, m1_mean = m1_mean, m1_high = m1_high,
     fc_low = fc_high, fc_mean = fc_mean, fc_high = fc_high, beta_low = beta_low, beta_mean = beta_mean, beta_high = beta_high)

    # color = "r"
    # fig, ax = plt.subplots(1, 1, figsize=(10, 8), sharex=True)
    # # Plot fill only for points 3 onward
    # ax.fill_between(r[:], xip_low[:], xip_high[:], color=color, alpha=0.3)

    # # Plot full halo model line
    # ax.errorbar(r, xi, yerr= np.sqrt(np.diag(dd_cov)), color="k", lw=2, linestyle='', label='ACF', marker="o")

    # ax.loglog(r, xip_mean, color="b", lw=2, linestyle='-', label='Halo model')
    # #ax.loglog(r, onehalo_mean + twohalo_mean + 2*(- ic + shot_noise), color=color, lw=2, ls='-', label='1&2-halo term')

    # ax.loglog(r, onehalo_mean - ic + shot_noise, color=color, lw=2, ls='dashdot', label='1-halo term')

    # ax.loglog(r, twohalo_mean - ic + shot_noise, color=color, lw=2, ls='dashed', label='2-halo term')

    # ax.set_xlabel(r"$\theta$ [degrees]", fontsize=14)
    # ax.set_ylabel(r"w($\theta$)", fontsize=14)
    # plt.legend()
    # fig.savefig("Figures/acf_1n2haloterm_%i_%i" %(ii, jj))

# tau = reader.get_autocorr_time()
# print(tau)