import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
from scipy.interpolate import CubicSpline
from tqdm import tqdm
from contextlib import nullcontext

class swarm:
    """Defines all the parameters to construct a swarm of boids.
    If vis=True, an animation of the boids with trails is saved as an mp4 file.
    """
    # Trails
    def initialize_boids_trails(self):
        self.boids_trails = np.zeros((self.trail_len,self.N,2))
        self.boids_trails[:] = self.x.T
        self.opacities = np.linspace(0., 0.3, self.trail_len-1)
        self.colors = np.zeros((self.N * (self.trail_len - 1), 4))
        self.colors[:, :3] = [0, 0, 0]
        self.colors[:, 3] = np.tile(self.opacities, self.N)
        self.boids_segments = np.stack([self.boids_trails[:-1], self.boids_trails[1:]],axis=2).transpose(1, 0, 2, 3).reshape(-1, 2, 2)
        self.lc_boids = LineCollection(self.boids_segments,colors=self.colors,linewidths=2)
        self.ax.add_collection(self.lc_boids)
        return self.boids_trails, self.lc_boids

    def update_plot(self):
        # Update plot
        self.fig.canvas.draw_idle()

        self.t_plot.set_text(f't={t:.0f}')
        self.boids_plot.set_offsets(self.x.T)

        # Plot trails
        self.boids_trails[:-1] = self.boids_trails[1:]
        self.boids_trails[-1] = self.x.T
        self.boids_segments = np.stack([self.boids_trails[:-1], self.boids_trails[1:]],axis=2).transpose(1, 0, 2, 3).reshape(-1, 2, 2)
        self.lc_boids.set_segments(self.boids_segments)

    # ===============
    # Initialization
    # ===============
    def __init__(self,
        # Parameters
        r_r = 1., # Repulsion radius
        r_a = 1., # Alignment radius
        r_p = 2., # Predator radius
        s = 10., # Speed reference for friction force
        dt = 0.02,
        tf = 50,
        N = 200, # Number of boids

        x_h = np.zeros((2,1)), # Homing position

        # Forces Weights
        K_r = 2.,
        K_a = 0.01,
        K_h = 2.,
        K_f = 20.,
        K_p = 100.,

        # Force limitations parameters
        alpha = 200,
        B = 0.1,

        # Random generator seed
        rng_seed = 123,

        vis=False, # Create mp4 video in the same evolution loop
        # Visualization parameters 
        trail_len = 5,
        vis_file = None):

        self.r_r = r_r
        self.r_a = r_a
        self.r_p = r_p
        self.s = s
        self.dt = dt
        self.tf = tf
        self.N = N
        self.x_h = x_h
        self.K_r = K_r
        self.K_a = K_a
        self.K_h = K_h
        self.K_f = K_f
        self.K_p = K_p
        self.alpha = alpha
        self.B = B
        self.rng_seed = rng_seed
        self.vis = vis
        self.trail_len = trail_len

        self.rng = np.random.default_rng(seed=123)

        self.x = self.rng.random((2,self.N))*10 - 5
        self.v = np.zeros((2,self.N))
        self.F = np.zeros((2,self.N))

        # ===============
        # Visualization
        # ===============
        if self.vis==True:
            self.vis_file = vis_file
            self.fig, self.ax = plt.subplots(1,1,layout='tight')
            self.ax.set_xlim(-10,10)
            self.ax.set_ylim(-10,10)
            self.boids_plot = self.ax.scatter(self.x[0,:], self.x[1,:], color = 'black', zorder = 1, s=10)
            self.t_plot = self.ax.text(0.88,0.94,f't={0}', transform=self.ax.transAxes, fontsize = 10, bbox = dict(boxstyle="round", facecolor="white"))
            self.initialize_boids_trails()

        print("Swarm created.")

    # Adjacency matrices
    def adj_matrix(self,R):
        adjacency_mat = np.zeros((self.N,self.N), dtype=int)
        for i in range(self.N):
            for j in range(i+1,self.N):
                if np.linalg.norm(self.x[:,i]-self.x[:,j]) < R:
                    adjacency_mat[i,j] = 1
                    adjacency_mat[j,i] = 1
        return adjacency_mat
    # Forces
    def update_forces(self, x_p):
        adj_mat_alignment = self.adj_matrix(self.r_a)
        adj_mat_repulsion = self.adj_matrix(self.r_r)

        self.F = np.zeros((2,self.N))
        for i in range(self.N):
            for j in range(i+1, self.N):
                # Repulsion
                if adj_mat_repulsion[i,j] == 1 and np.linalg.norm(self.x[:,i] - self.x[:,j]) > 1e-12:
                    self.F[:,i] += self.K_r * (self.x[:,i] - self.x[:,j]) / (np.sum((self.x[:,i]-self.x[:,j])**2))
                # Alignment
                if adj_mat_alignment[i,j] == 1:
                    self.F[:,i] += self.K_a * (self.v[:,j] - self.v[:,i])
                self.F[:,j] += -self.F[:,i]
            # Homing
            self.F[:,i] += self.K_h * (self.x_h[:,0] - self.x[:,i])
            # Friction
            speed = np.linalg.norm(self.v[:,i])
            if speed > 1e-12:
                self.F[:,i] -= self.K_f * (self.v[:,i]/speed) * (np.linalg.norm(self.v[:,i]) - self.s) / self.s
            # Predator
            distance_predator = np.linalg.norm(self.x[:,i] - x_p[:2])
            if distance_predator < self.r_p and distance_predator > 1e-12:
                self.F[:,i] += self.K_p * (self.x[:,i] - x_p[:2]) / (distance_predator**2)
        self.F = self.alpha * np.tanh(self.B*self.F)
        return self.F

    def step(self):
        # Update boids positions and velocities
        self.v += self.dt*self.F
        self.x += self.dt*self.v


class lorenz_predator:
    """Creates a predator that follows a predefined trajectory from the Lorenz system."""
    x_p_traj = []

    def initialize_predator_trail(self,fig,ax):
        self.predator_trail = np.zeros((self.trail_len,2))
        self.predator_trail[:] = self.x_p[:2]
        self.t_cs = np.arange(self.trail_len)
        self.cs = CubicSpline(self.t_cs, self.predator_trail, axis=0)
        self.predator_trail_smooth = self.cs(np.linspace(0, self.trail_len - 1, 5 * self.trail_len))
        self.colors_pred = np.zeros(((self.trail_len-1)*5,4))
        self.colors_pred[:,:3] = [1,0,0]
        self.colors_pred[:, 3] = np.linspace(0.1, 0.8, (self.trail_len-1)*5)
        self.predator_segments = np.stack([self.predator_trail_smooth[:-1],self.predator_trail_smooth[1:]],axis=1)
        self.lc_predator = LineCollection(self.predator_segments,colors=self.colors_pred,linewidths=2)
        ax.add_collection(self.lc_predator)
        return self.predator_trail, self.lc_predator,self.t_cs

    def __init__(self,
        # Lorenz system parameters
        sigma = 10.,
        rho = 28.,
        beta = 8./3.,
        trail_len = 5):

        self.sigma = sigma
        self.rho = rho
        self.beta = beta

        self.x_p = np.array([8,8,27])
        self.trail_len = trail_len

    # ----------------------
    # Predator trajectory
    # ----------------------
    def step(self,dt):
        x,y,z = self.x_p
        x_new = self.x_p[0] + dt * (self.sigma*(y-x))
        y_new = self.x_p[1] +  dt * (x*(self.rho - z) - y)
        z_new = self.x_p[2] + dt * (x*y - self.beta*z)
        self.x_p = np.array([x_new, y_new,z_new])
        return self.x_p

    def create_trajectory(self,tf,dt):
        self.x_p_traj.append(self.x_p)
        for t in np.arange(0,tf,dt):
            self.x_p_traj.append(self.step(dt))
        self.x_p_traj = np.array(self.x_p_traj)
        return self.x_p_traj

    def rescale_trajectory(self,mean=0,var=4):
        print("Rescaling Lorenz system trajectory")
        self.x_p_traj = np.sqrt(var) * (self.x_p_traj-np.average(self.x_p_traj, axis=0)) / np.std(self.x_p_traj,axis=0) + mean
        self.x_p = self.x_p_traj[0]
        return self.x_p_traj

    def plot_predator(self,fig,ax):
        self.predator_plot = ax.scatter(self.x_p[0],self.x_p[1], color='red', zorder=2, s=10)

    def update_plot(self):
        self.predator_plot.set_offsets(self.x_p[:2])
        self.predator_trail[:-1] = self.predator_trail[1:]
        self.predator_trail[-1] = self.x_p[:2]
        self.cs = CubicSpline(self.t_cs, self.predator_trail, axis=0)
        self.predator_trail_smooth = self.cs(self.t_cs)
        self.predator_segments = np.stack([self.predator_trail_smooth[:-1], self.predator_trail_smooth[1:]], axis=1)
        self.lc_predator.set_segments(self.predator_segments)



# # Adjacency matrices
# def adj_matrix(x,R):
#     adjacency_mat = np.zeros((N,N), dtype=int)
#     for i in range(N):
#         for j in range(i+1,N):
#             if np.linalg.norm(x[:,i]-x[:,j]) < R:
#                 adjacency_mat[i,j] = 1
#                 adjacency_mat[j,i] = 1
#     return adjacency_mat
# x = np.zeros((2,N))
# adj_mat_alignment = adj_matrix(x,r_a)
# adj_mat_repulsion = adj_matrix(x,r_r)

# # Forces
# def update_forces(x,v):
#     F = np.zeros((2,N))
#     for i in range(N):
#         for j in range(i+1, N):
#             # Repulsion
#             if adj_mat_repulsion[i,j] == 1 and np.linalg.norm(x[:,i] - x[:,j]) > 1e-12:
#                 F[:,i] += K_r * (x[:,i] - x[:,j]) / (np.sum((x[:,i]-x[:,j])**2))
#             # Alignment
#             if adj_mat_alignment[i,j] == 1:
#                 F[:,i] += K_a * (v[:,j] - v[:,i])
#             F[:,j] += -F[:,i]
#         # Homing
#         F[:,i] += K_h * (x_h[:,0] - x[:,i])
#         # Friction
#         speed = np.linalg.norm(v[:,i])
#         if speed > 1e-12:
#             F[:,i] -= K_f * (v[:,i]/speed) * (np.linalg.norm(v[:,i]) - s) / s
#         # Predator
#         distance_predator = np.linalg.norm(x[:,i] - x_p[:2])
#         if distance_predator < r_p and distance_predator > 1e-12:
#             F[:,i] += K_p * (x[:,i] - x_p[:2]) / (distance_predator**2)
#     return alpha * np.tanh(B*F)

# # ----------------------
# # Predator trajectory
# # ----------------------
# def lorenz_system_step(x_p,dt):
#     x,y,z = x_p
#     x_new = x_p[0] + dt * (sigma*(y-x))
#     y_new = x_p[1] +  dt * (x*(rho - z) - y)
#     z_new = x_p[2] + dt * (x*y - beta*z)
#     return [x_new, y_new,z_new]

# ===============
# Initialization
# ===============

# print("Rescaling Lorenz system trajectory")

# x_p_traj = [x_p[:,0]]
# for t in np.arange(0,tf,dt):
#     x_p_traj.append(lorenz_system_step(x_p_traj[-1],dt))

# x_p_traj = np.array(x_p_traj)
# x_p_traj = 2* (x_p_traj-np.average(x_p_traj, axis=0)) / np.std(x_p_traj,axis=0)
# x_p = x_p_traj[0]

# adj_mat_alignment = adj_matrix(x,r_a)
# adj_mat_repulsion = adj_matrix(x,r_r)
# F = update_forces(x,v)

# ===============
# Visualization
# ===============
# fig, ax = plt.subplots(1,1,layout='tight')
# ax.set_xlim(-10,10)
# ax.set_ylim(-10,10)
# boids_plot = ax.scatter(x[0,:], x[1,:], color = 'black', zorder = 1, s=10)
# predator_plot = ax.scatter(x_p[0],x_p[1], color='red', zorder=2, s=10)
# t_plot = ax.text(0.88,0.94,f't={0}', transform=ax.transAxes, fontsize = 10, bbox = dict(boxstyle="round", facecolor="white"))
#plt.ion()

# # Trails
# def initialize_boids_trails(fig,ax,x,N,trail_len):
#     boids_trails = np.zeros((trail_len,N,2))
#     boids_trails[:] = x.T
#     opacities = np.linspace(0., 0.3, trail_len-1)
#     colors = np.zeros((N * (trail_len - 1), 4))
#     colors[:, :3] = [0, 0, 0]
#     colors[:, 3] = np.tile(opacities, N)
#     boids_segments = np.stack([boids_trails[:-1], boids_trails[1:]],axis=2).transpose(1, 0, 2, 3).reshape(-1, 2, 2)
#     lc_boids = LineCollection(boids_segments,colors=colors,linewidths=2)
#     ax.add_collection(lc_boids)
#     return boids_trails, lc_boids
# boids_trails, lc_boids = initialize_boids_trails(fig,ax,x,N,trail_len)

# def initialize_predator_trail(fig,ax,x_p,trail_len):
#     predator_trail = np.zeros((trail_len,2))
#     predator_trail[:] = x_p[:2]
#     t_cs = np.arange(trail_len)
#     cs = CubicSpline(t_cs, predator_trail, axis=0)
#     predator_trail_smooth = cs(np.linspace(0, trail_len - 1, 5 * trail_len))
#     colors_pred = np.zeros(((trail_len-1)*5,4))
#     colors_pred[:,:3] = [1,0,0]
#     colors_pred[:, 3] = np.linspace(0.1, 0.8, (trail_len-1)*5)
#     predator_segments = np.stack([predator_trail_smooth[:-1],predator_trail_smooth[1:]],axis=1)
#     lc_predator = LineCollection(predator_segments,colors=colors_pred,linewidths=2)
#     ax.add_collection(lc_predator)
#     return predator_trail, lc_predator,t_cs
# predator_trail, lc_predator ,t_cs= initialize_predator_trail(fig,ax,x_p,trail_len)
if __name__ == '__main__':

    s = swarm(vis=True,vis_file="results/swarm_trails_2.mp4")
    p = lorenz_predator()
    p.create_trajectory(s.tf,s.dt)
    p.rescale_trajectory()

    if s.vis == True:
        p.plot_predator(s.fig,s.ax)
        p.initialize_predator_trail(s.fig,s.ax)

    # ==============
    # Main loop
    # ==============

    # GIF
    if s.vis == True:
        writer = FFMpegWriter(fps=15)

    i=0
    print("Main loop starting")
    with writer.saving(s.fig, s.vis_file, dpi=200) if s.vis==True else nullcontext():
        for t in tqdm(np.arange(0,s.tf,s.dt)):
            # Update predator position
            p.x_p = p.x_p_traj[i]
            i += 1

            s.update_forces(p.x_p)
            s.step()

            # # Update forces
            # adj_mat_alignment = adj_matrix(x,r_a)
            # adj_mat_repulsion = adj_matrix(x,r_r)
            # F = update_forces(x,v)

            # # Update boids positions and velocities
            # v += dt*F
            # x += dt*v

            if s.vis == True:
                s.update_plot()
                p.update_plot()
                plt.pause(0.02)
                #GIF
                writer.grab_frame()


    plt.close(s.fig)