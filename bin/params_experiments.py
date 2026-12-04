from swarm import swarm, lorenz_predator
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm import tqdm
from itertools import product

if __name__ == '__main__':
    K_rs = np.logspace(-3,2,20)
    K_as = np.logspace(-3,2,20)

    with tqdm(total=len(K_rs)*len(K_as)) as pbar:
        for K_r,K_a in product(K_rs,K_as):
            pbar.set_description(f'K_r: {K_r:.2e}, K_a: {K_a:.2e}')
            xs = []
            vs = []

            s = swarm(vis=False,K_a=K_a,K_r=K_r)
            filename = f'data/xv_Kr{K_r:.2f}_Ka{K_a:.2f}.npz'
            p = lorenz_predator()
            p.create_trajectory(s.tf,s.dt)
            p.rescale_trajectory()

            ts = np.arange(0,s.tf,s.dt)
            xs.append(s.x)
            vs.append(s.v)
            i = 0
            for t in tqdm(ts, leave=False, desc='Time'):
                # Update predator position
                p.x_p = p.x_p_traj[i]
                i += 1

                s.update_forces(p.x_p)
                s.step()
                xs.append(s.x)
                vs.append(s.v)
            np.savez_compressed(filename, ts=ts, xs=xs, vs=vs, x_pred=p.x_p_traj)
            pbar.update(1)