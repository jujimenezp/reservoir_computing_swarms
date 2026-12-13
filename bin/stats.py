import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from reservoir import divide_input_data
plt.rcParams['font.size'] = 18

def performance(x_pred,x_target):
    R = np.mean(x_pred * x_target)/np.sqrt(np.mean(x_target**2) * np.mean(x_pred**2))
    return R

if __name__ == '__main__':
    K_rs = np.logspace(-3,2,20)[::2]
    K_as = np.logspace(-3,2,20)[::2]
    #K_r, K_a = [2.637,0.01129]
    R_obs = []
    R_nonaut = []
    R_esn = []
    for K_a in K_as:
        for K_r in K_rs:
            filename = f'data/long_forecasts2/Y_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
            file_stats = np.load(filename)
            filename_data = f'data/longtime2/xv_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
            file = np.load(filename_data)

            ts = file_stats['ts']
            Y_obs = file_stats['Y_obs']
            Y_nonaut = file_stats['Y_nonaut']
            Y_esn = file_stats['Y_esn']
            #xs = file['xs'].transpose(1,2,0) #[dim,N,t]
            x_pred = file['x_pred'].T[:2]
                
            # Divide data into training and testing sets
            spinup_len = 100 
            train_len = 1850
            test_len = 500
            spinup_u, train_u, target_u, x_target = divide_input_data(x_pred,spinup_len,train_len,test_len)

            R_obs.append(performance(Y_obs,x_target).copy())
            R_nonaut.append(performance(Y_nonaut,x_target))
            R_esn.append(performance(Y_esn,x_target))

            # print(f'Performance obs: {performance(Y_obs,x_target)}')
            # print(f'Performance nonaut: {performance(Y_nonaut,x_target)}')
            # print(f'Performance esn: {performance(Y_esn,x_target)}')

    R_obs = np.array(R_obs).reshape(len(K_rs),len(K_as))
    R_nonaut = np.array(R_nonaut).reshape(len(K_rs),len(K_as))
    R_esn = np.array(R_esn).reshape(len(K_rs),len(K_as))
    print(K_rs)

    fig,ax = plt.subplots(1,1,layout='tight')
    ax.set_xscale = 'log'
    ax.set_yscale = 'log'
    sns.heatmap(R_obs, ax=ax, vmin=0, vmax=1, cmap='viridis', cbar_kws={"ticks": [0.0, 0.5, 1.0], 'label': 'Performance'})
    print(np.max(R_obs))
    ax.invert_yaxis()
    ax.set_xlabel(r'$K_r$')
    ax.set_ylabel(r'$K_a$', rotation=0, labelpad=15)
    ax.set_xticks([0.5,5,9.5],[r'$10^{-2}$',r'$10^{0}$',r'$10^{2}$'])
    ax.set_yticks([0.5,5,9.5],[r'$10^{-2}$',r'$10^{0}$',r'$10^{2}$'], rotation=0)
    #plt.savefig('results/R_obs.svg', format='svg', bbox_inches='tight')
    plt.show()

    # fig, (ax1,ax2) = plt.subplots(2,1,layout='tight')
    # ax1.plot(ts[:test_len],x_target[0])
    # ax1.plot(ts[:test_len],Y_obs[0], label='Y_obs')
    # ax1.plot(ts[:test_len],Y_esn[0], label='Y_esn')
    # ax1.plot(ts[:test_len],Y_nonaut[0], label='Y_nonaut')

    # ax2.plot(ts[:test_len],x_target[1])
    # ax2.plot(ts[:test_len],Y_obs[1], label='Y_obs')
    # ax2.plot(ts[:test_len],Y_esn[1], label='Y_esn')
    # ax2.plot(ts[:test_len],Y_nonaut[1], label='Y_nonaut')
    # ax1.legend()
    #plt.show()