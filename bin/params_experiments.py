from swarm import *
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm.contrib.concurrent import process_map
from tqdm import tqdm
from itertools import product

def main_loop(pair):
    K_r,K_a = pair
    xs = []
    vs = []
    adj_mat_alignment = []
    adj_mat_repulsion = []

    s = swarm(vis=False,K_a=K_a,K_r=K_r,tf=100,rng_seed=57468393)
    filename = f'data/longtime2/xv_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
    p = lorenz_predator()
    p.create_trajectory(s.tf,s.dt)
    p.rescale_trajectory()

    ts = np.arange(0,s.tf,s.dt)
    xs.append(s.x.copy())
    vs.append(s.v.copy())
    adj_mat_alignment.append(s.adj_mat_alignment.copy())
    adj_mat_repulsion.append(s.adj_mat_repulsion.copy())
    i = 0
    for t in ts:
        # Update predator position
        p.x_p = p.x_p_traj[i]
        i += 1

        s.update_forces(p.x_p)
        s.step()
        xs.append(s.x.copy())
        vs.append(s.v.copy())
        adj_mat_alignment.append(s.adj_mat_alignment.copy())
        adj_mat_repulsion.append(s.adj_mat_repulsion.copy())
    np.savez_compressed(filename, ts=ts, xs=xs, vs=vs, x_pred=p.x_p_traj, adj_mat_alignment=adj_mat_alignment, adj_mat_repulsion=adj_mat_repulsion)

if __name__ == '__main__':
    K_rs = np.logspace(-3,2,20)
    K_as = np.logspace(-3,2,20)
    K_rs = K_rs[::2]
    K_as = K_as[::2]
    items = list(product(K_rs,K_as))

    process_map(main_loop,items,max_workers=6)