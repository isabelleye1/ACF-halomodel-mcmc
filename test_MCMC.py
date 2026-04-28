from MCMC_halomodel import *

import emcee
from schwimmbad import MPIPool
import numpy as np
import time

soln = np.array(theta_0)#[None,:]      #inital guess

print(soln)
pos = soln + 1e-4 * np.random.randn(2**(len(theta_0)+1), len(theta_0))
#pos = soln + 1e-4 * np.random.randn(64, len(theta_0))
nwalkers, ndim = pos.shape

prob, blob = log_probability(soln, theta_degree, np.array(data_2["xi"]), C_inv, np.array(shot_noise), np.array(ic), 3)

print(prob, blob)