import numpy as np
from scipy.sparse import random_array as sprand
from scipy.sparse.linalg import eigs
from scipy.stats import qmc
from swarm import *

def gaussian(x,mu,sigma):
    return np.exp(-0.5/sigma**2 * (np.sum((x-mu)**2)))

# ==================
# CLASSIC ESN ARCHITECTURE
# ==================
class esn:
    """Constructs the architecture of an Echo State Network."""
    def __init__(self,
        N = 300, # Reservoir size
        N_input = 3, # Input dimension
        W_in = None, # Input matrix
        W = None, # Reservoir matrix
        W_out = None, # Output matrix
        r = None, # Reservoir state vector
        res_rho = None, # Spectra radius of W
        res_density = 0.5, # Density of nonzero elements in W
        input_scaling = 0.1, # Scaling of elements in W_in
        f = np.tanh, # Nonlinear function
        alpha = 0.3, # Leaking rate
        sigma_b = 0, # Bias constant
        beta = 1e-10, # Ridge regularization parameter
        rng_seed = 12457517479455724223968883834438241710): # Random generator seed

        self.N = N
        self.N_input = N_input
        self.W_in = W_in
        self.W = W
        self.W_out = W_out
        self.r = r
        self.res_rho = res_rho
        self.res_density = res_density
        self.input_scaling = input_scaling
        self.f = f
        self.alpha = alpha
        self.sigma_b = sigma_b
        self.beta = beta
        self.rng_seed = rng_seed

        self.rng = np.random.default_rng(seed=self.rng_seed)
        if r is None:
            self.r = np.zeros(N)
        if W_in is None:
            self.W_in = input_scaling * self.rng.normal(size=(N,N_input))
        else:
            self.input_scaling = None
        if W is None:
            self.W = sprand((N,N), density=self.res_density, rng=self.rng, format='csr').toarray()
        if res_rho is None:
            self.res_rho = np.abs(eigs(self.W, k=1, which='LM')[0][0])
        else:
            eig = np.abs(eigs(self.W, k=1, which='LM')[0][0])
            self.W *= self.res_rho/eig #Rescale W spectral radius

    def update_reservoir_state(self, u):
        """Update the reservoir vector state with u as input vector."""
        # Follows the formula x = α*tanh.(W*x + W_in*u .+ σ_b) +(1-α)*x
        self.r = self.alpha * self.f(self.W @ self.r + self.W_in @ u + self.sigma_b) + (1 - self.alpha) * self.r
    
    def spinup(self, spinup_u):
        """Spinup step."""
        for i in range(spinup_u.shape[1]):
            self.update_reservoir_state(spinup_u[:,i])

    def set_reservoir_state(self, train_u):
        """Evolve the vector state r with the training dataset and prepares the matrix r_mat for training."""
        r_mat = []
        for i in range(train_u.shape[1]):
            self.update_reservoir_state(train_u[:,i])
            r_mat.append(self.r.copy())
        self.r_mat = np.array(r_mat).T
        return self.r_mat

    def train_reservoir(self, target_u):
        """Finds the matrix W_out by solving the least squares problem."""
        # W_out = target_u * x' * (x * x' + beta * I)^-1
        self.W_out = np.linalg.lstsq((self.r_mat @ self.r_mat.T + self.beta * np.identity(self.N)).T, (target_u @ self.r_mat.T).T)[0].T
        return self.W_out

    def forecast(self, test_len):
        """Uses the current state of the vector r and the trained matrix W_out to forecast the test dataset."""
        Y = []
        for i in range(test_len):
            y = self.W_out @ self.r
            self.update_reservoir_state(y)
            Y.append(y.copy())
        self.Y = np.array(Y).T
        return self.Y

    def manual_forecast(self, r_mat_test):
        "Use states from r_mat_test instead of updating with update_reservoir_state()"
        Y = []
        for i in range(r_mat_test.shape[1]):
            self.r = r_mat_test[:,i]
            y = self.W_out @ self.r
            Y.append(y.copy())
        self.Y = np.array(Y).T
        return self.Y

# ==================
# SWARM DYNAMICS ARCHITECTURE
# ==================

class swarm_esn(esn):
    """Class inherited from esn that changes the update_reservoir_state rule for the swarm dynamic rule."""
    def __init__(self,
            N = 300, # Reservoir size
            N_input = 3, # Input dimension
            W_in = None, # Input matrix
            W = None, # Reservoir matrix
            W_out = None, # Output matrix
            r = None, # Reservoir state vector
            res_rho = None, # Spectra radius of W
            res_density = 0.5, # Density of nonzero elements in W
            input_scaling = 0.1, # Scaling of elements in W_in
            f = np.tanh, # Nonlinear function
            alpha = 0.3, # Leaking rate
            sigma_b = 0, # Bias constant
            beta = 1e-10, # Ridge regularization parameter
            rng_seed = 12457517479455724223968883834438241710, # Random generator seed
            xs_init = None, # Initial swarm states
            vs_init = None, # Initial swarm velocities
            **swarm_kwargs): # Swarm parameters 
        super().__init__(N,N_input,W_in,W,W_out,r,res_rho,res_density,input_scaling,
                         f,alpha,sigma_b,beta,rng_seed)
        self.s = swarm(N=xs_init.shape[1], vis=False, **swarm_kwargs)
        self.s.x = xs_init
        self.s.v = vs_init
        self.r = xs_init.flatten()

    def update_reservoir_state(self, x_p):
        self.s.update_forces(x_p)
        self.s.step()
        self.r = self.s.x.flatten()


# ==================
# OBSERVATION KERNELS ARCHITECTURE
# ==================

class observation_esn(swarm_esn):
    """Inherited from swarm_esn. Defines the reservoir state as observation kernels."""
    def r_from_xv(self,xv=None):
        r1 = []
        r2 = []
        r3 = []
        if xv is None:
            aux = [[gaussian(self.s.x[:,i],self.kernel_pos[:,j],self.kernel_widths[j]) for i in range(self.s.N)] for j in range(self.N_kernels)]
            for j in range(self.N_kernels):
                r1.append(np.sum(aux[j]))
                r2.append(aux[j] @ self.s.v[0])
                r3.append(aux[j] @ self.s.v[1])
            self.r = np.concatenate((r1,r2,r3))
        else:
            x,v = xv
            for j in range(self.N_kernels):
                r1.append(np.sum([gaussian(x[:,i],self.kernel_pos[:,j],self.kernel_widths[j]) for i in range(self.s.N)]))
                r2.append(np.sum([gaussian(x[:,i],self.kernel_pos[:,j],self.kernel_widths[j]) * v[0,i] for i in range(self.s.N)]))
                r3.append(np.sum([gaussian(x[:,i],self.kernel_pos[:,j],self.kernel_widths[j]) * v[1,i] for i in range(self.s.N)]))
            self.r = np.concatenate((r1,r2,r3))
        return self.r

    def __init__(self,
                N = 600, # Reservoir size
                N_input = 2, # Input dimension
                W_in = None, # Input matrix
                W = None, # Reservoir matrix
                W_out = None, # Output matrix
                r = None, # Reservoir state vector
                res_rho = None, # Spectra radius of W
                res_density = 0.5, # Density of nonzero elements in W
                input_scaling = 0.1, # Scaling of elements in W_in
                f = np.tanh, # Nonlinear function
                alpha = 0.3, # Leaking rate
                sigma_b = 0, # Bias constant
                beta = 1e-10, # Ridge regularization parameter
                rng_seed = 12457517479455724223968883834438241710, # Random generator seed
                xs_init = None, # Initial swarm states
                vs_init = None, # Initial swarm velocities
                N_kernels = 200, # Number of Gaussian kernels
                kernel_type = 'gaussian', #Kernels' function. 
                kernel_generator = 'qmc', #How to generate kernel centers and widths
                kernel_bounds = ([-7.5,-7.5],[7.5,7.5]),
                **swarm_kwargs): # Swarm parameters 
        super().__init__(N, N_input, W_in, W, W_out, r, res_rho, res_density, input_scaling, f,
                         alpha, sigma_b, beta, rng_seed, xs_init,vs_init)
        self.N_kernels = N_kernels
        if kernel_generator == 'qmc':
            sampler = qmc.Halton(d=2, scramble=False)
            self.kernel_pos = qmc.scale(sampler.random(self.N_kernels), *kernel_bounds).T
        elif kernel_generator == 'normal':
            self.kernel_pos = np.fabs(kernel_bounds[0,0]-kernel_bounds[1,1]) * self.rng.normal(size=(N_input,N_kernels))
        elif kernel_generator == 'swarm':
            pass
        self.kernel_widths = 0.1 + 0.25*np.linalg.norm(self.kernel_pos, axis=0)
        self.r = self.r_from_xv()

    def spinup(self, spinup_u):
        """Spinup step."""
        for i in tqdm(range(spinup_u.shape[1]), desc='spinup', leave=False):
            self.update_reservoir_state(spinup_u[:,i])

    def set_reservoir_state(self, train_u):
        """Evolve the vector state r with the training dataset and prepares the matrix r_mat for training."""
        r_mat = []
        for i in tqdm(range(train_u.shape[1]), desc='set_res_state'):
            self.update_reservoir_state(train_u[:,i])
            r_mat.append(self.r.copy())
        self.r_mat = np.array(r_mat).T
        return self.r_mat


    def update_reservoir_state(self, x_p):
        self.s.update_forces(x_p)
        self.s.step()
        self.r = self.r_from_xv()


def divide_input_data(u, spinup_len, train_len, test_len=None):
    """Separates the input data in 4 sets (spinup, train, target, and forecast) sequentially (u's columns should be timesteps)."""
    spinup_u = u[:,:spinup_len]
    train_u = u[:,spinup_len:(spinup_len+train_len)]
    target_u = u[:,(spinup_len+1):(spinup_len+train_len+1)]
    if test_len is None:
        test_u = u[:,(spinup_len+train_len):]
    else:
        test_u = u[:,(spinup_len+train_len):(spinup_len+train_len+test_len)]
    return spinup_u, train_u, target_u, test_u

if __name__ == '__main__':
    rc = esn(N=500)
    print(rc.W_in)
    print(rc.W)