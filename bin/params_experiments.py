from swarm import swarm, lorenz_predator
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm.contrib.concurrent import process_map
from tqdm import tqdm
from itertools import product

def main_loop(pair):
    K_r,K_a = pair
    xs = []
    vs = []

    s = swarm(vis=False,K_a=K_a,K_r=K_r)
    filename = f'data/xv_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
    p = lorenz_predator()
    p.create_trajectory(s.tf,s.dt)
    p.rescale_trajectory()

    ts = np.arange(0,s.tf,s.dt)
    xs.append(s.x.copy())
    vs.append(s.v.copy())
    i = 0
    for t in ts:
        # Update predator position
        p.x_p = p.x_p_traj[i]
        i += 1

        s.update_forces(p.x_p)
        s.step()
        xs.append(s.x.copy())
        vs.append(s.v.copy())
    np.savez_compressed(filename, ts=ts, xs=xs, vs=vs, x_pred=p.x_p_traj)

if __name__ == '__main__':
    K_rs = np.logspace(-3,2,20)
    K_as = np.logspace(-3,2,20)
    items = list(product(K_rs,K_as))

    process_map(main_loop,items,max_workers=6)
