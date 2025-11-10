from MCMC_halomodel import *

import emcee
from schwimmbad import MPIPool
import numpy as np
import time

# MPI Pool setup
with MPIPool() as pool:
    if not pool.is_master():
        pool.wait()
        sys.exit(0)
            
    soln = np.array(theta_0)[None,:]      #inital guess

    pos = soln + 1e-4 * np.random.randn(2**(len(theta_0)+1), len(theta_0))
    #pos = soln + 1e-4 * np.random.randn(64, len(theta_0))
    nwalkers, ndim = pos.shape
    
    #"""
    
    # Setting up the backend with HDF5
    filename = "test_z3.h5"

    backend = emcee.backends.HDFBackend(filename)
    backend.reset(nwalkers, ndim)        # reset
    
    # fit with 3 less points
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_probability, 
        args=(theta_arcsec, np.array(data_2.xi), C_inv, np.array(shot_noise), np.array(ic), 3),
        pool=pool, backend=backend
    )
    
    nsteps = 3000
    
    start = time.time()
    sampler.run_mcmc(pos, nsteps)
    end = time.time()
    print(end - start)
    
    """
    # for runing extra steps
    
    nsteps = 3000
    
    new_backend = emcee.backends.HDFBackend(filename)
    print("Initial size: {0}".format(new_backend.iteration))
    new_sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_probability, args=(theta_arcsec, np.array(data_2.xi), C_inv, np.array(shot_noise), np.array(ic), 3), pool=pool, backend=new_backend
    )
    new_sampler.run_mcmc(None, nsteps)
    print("Final size: {0}".format(new_backend.iteration))
    
    #"""
