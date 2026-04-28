from MCMC_halomodel import *

import emcee
# from schwimmbad import MPIPool
from multiprocessing import Pool, cpu_count
import numpy as np
import time
import sys

restart = False
ncpu = cpu_count()
print("{0} CPUs".format(ncpu))

# MPI Pool setup
if __name__ == '__main__':
    print("Get here")
    with Pool(processes=32) as pool:
        print(ii, jj, flush=True)
        nsteps = 10000

        soln = np.array(theta_0)#[None,:]      #inital guess

        pos = soln + 1e-4 * np.random.randn(2**(len(theta_0)+1), len(theta_0))
        #pos = soln + 1e-4 * np.random.randn(64, len(theta_0))
        nwalkers, ndim = pos.shape
        print(nwalkers, ndim, flush=True)
        
        # Setting up the backend with HDF5
        filename = "/nvme1/scratch/anasir/data/output_%i_%i_%insteps_%iSrms.h5" %(ii,jj,nsteps, srms)

        backend = emcee.backends.HDFBackend(filename)
        
        if restart == False: # start from 0, otherwise continue from before
            backend.reset(nwalkers, ndim)        # reset
        else:
            print("Initial size: {0}".format(backend.iteration), flush=True)
        # fit with 3 less points
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_probability, 
            args=(theta_degree, np.array(data_2["xi"]), C_inv, np.array(shot_noise), np.array(ic), 0),
            pool=pool, backend=backend
        )
        
        
        start = time.time()
        if restart == False:
            sampler.run_mcmc(pos, nsteps, store=True)
        else:
            sampler.run_mcmc(None, int(nsteps), store=True)

        print("Initial size: {0}".format(backend.iteration), flush=True)
        end = time.time()
        print("It took", end - start, flush=True)

        # samples = sampler.get_chain()
        # flat_samples = sampler.get_chain(flat=True)

        # np.savez("/nvme1/scratch/anasir/data/chain_%i_%i_%isteps" %(ii,jj,nsteps), samples=samples, flat_samples=flat_samples)

        try:
            tau = sampler.get_autocorr_time()
            print(tau, flush=True)
            print("Mean acceptance fraction: {0:.3f}".format(np.mean(sampler.acceptance_fraction)), flush=True)
            np.savez("/nvme1/scratch/anasir/data/tau_acceptance_chain%isteps_%i_%i"%(ii,jj,nsteps), tau = tau, acceptance_fraction=np.mean(sampler.acceptance_fraction) )
        except:
            print("Can't save tau and acceptance_fraction", flush=True)
        print("done")
    """
    # for runing extra steps
    
    nsteps = 3000
    
    new_backend = emcee.backends.HDFBackend(filename)
    print("Initial size: {0}".format(new_backend.iteration))
    new_sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_probability, args=(theta_degree, np.array(data_2["xi"]), C_inv, np.array(shot_noise), np.array(ic), 3), pool=pool, backend=new_backend
    )
    new_sampler.run_mcmc(None, nsteps)
    print("Final size: {0}".format(new_backend.iteration))
    
    #"""
