from reservoir import *
from swarm import *
import matplotlib.pyplot as plt
from itertools import product
from tqdm.contrib.concurrent import process_map
plt.rcParams['font.size'] = 28


def main_loop(pair):
    K_r,K_a = pair
    filename_output = f'data/long_forecasts2/Y_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
    filename_data = f'data/longtime2/xv_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
    file = np.load(filename_data)

    ts = file['ts']
    xs = file['xs'].transpose(1,2,0) #[dim,N,t]
    vs = file['vs'].transpose(1,2,0)
    x_pred = file['x_pred'].T[:2,:xs.shape[2]]
    
    # Divide data into training and testing sets
    spinup_len = 200 
    train_len = 4000
    test_len = 800
    spinup_u, train_u, target_u, test_u = divide_input_data(x_pred,spinup_len,train_len,test_len)
    
    # The xy coordinates of the swarm are the states of the reservoir
    r_mat = xs.reshape(-1, xs.shape[2])[:,(spinup_len):(spinup_len+train_len)]
    r_mat_test = xs.reshape(-1, xs.shape[2])[:,(spinup_len+train_len-1):(spinup_len+train_len+test_len-1)]

    # Define echo state network (We only use this object to train and forecast)
    esn_classic = esn(N=r_mat.shape[0],N_input=2,res_rho=0.9, res_density=0.1, input_scaling=0.7)
    esn_classic.r_mat = r_mat

    # Training: Using r_mat and target_u to find W_out
    W_out = esn_classic.train_reservoir(target_u)

    # Nonautonomous swarm forecasting
    Y_nonaut = esn_classic.manual_forecast(r_mat_test)

    # Autonomous swarm forecasting using esn classic architecture
    # with parameters from lorenz_example
    esn_classic.spinup(spinup_u)
    esn_classic.set_reservoir_state(train_u)
    esn_classic.train_reservoir(target_u)

    # esn_classic.r = r_mat_test[:,0]
    Y_esn = esn_classic.forecast(test_len)

    # Observation esn forecasting
    esn_obs = observation_esn(N=600,N_input=2, N_kernels=200, input_scaling=0.5, kernel_generator='normal', xs_init=xs[:,:,0], vs_init=vs[:,:,0], K_r=K_r,K_a=K_a)
    esn_obs.spinup(spinup_u)
    r_mat_train_obs = esn_obs.set_reservoir_state(train_u)
    r_init_obs = esn_obs.r
    esn_obs.train_reservoir(target_u)
    r_mat_test_obs = np.array([esn_obs.r_from_xv((xs[:,:,i],vs[:,:,i])) for i in range(spinup_len+train_len,spinup_len+train_len+test_len)]).T
    esn_obs.r = r_init_obs
    Y_obs = esn_obs.manual_forecast(r_mat_test_obs)

    np.savez_compressed(filename_output, ts=ts, Y_nonaut=Y_nonaut, Y_esn=Y_esn, Y_obs=Y_obs, r_mat_train_obs=r_mat_train_obs, r_mat_test_obs=r_mat_test_obs, test_u=test_u)


if __name__ == '__main__':

    K_rs = np.logspace(-3,2,20)
    K_as = np.logspace(-3,2,20)
    K_rs = K_rs[::2]
    K_as = K_as[::2]
    items = list(product(K_rs,K_as))



    process_map(main_loop,items,max_workers=8)

    # K_r = K_rs[8]
    # K_a = K_as[5]
    # print(K_r,K_a)
    # filename = f'data/xv_Kr{K_r:.4g}_Ka{K_a:.4g}.npz'
    # #filename = 'data/xv_Kr0.4281_Ka0.01129.npz'
    # #filename = 'data/xv_Kr1.438_Ka0.01129.npz'
    # file = np.load(filename)

    # ts = file['ts']
    # xs = file['xs'].transpose(1,2,0) #[dim,N,t]
    # vs = file['vs'].transpose(1,2,0)
    # x_pred = file['x_pred'].T[:2,:xs.shape[2]]

    # # Divide data into training and testing sets
    # spinup_len = 100 
    # train_len = 1850
    # test_len = 500
    # spinup_u, train_u, target_u, test_u = divide_input_data(x_pred,spinup_len,train_len,test_len)

    # # The xy coordinates of the swarm are the states of the reservoir
    # r_mat = xs.reshape(-1, xs.shape[2])[:,(spinup_len):(spinup_len+train_len)]
    # r_mat_test = xs.reshape(-1, xs.shape[2])[:,(spinup_len+train_len-1):(spinup_len+train_len+test_len-1)]

    # # Define echo state network (We only use this object to train and forecast)
    # esn_classic = esn(N=r_mat.shape[0],N_input=2,res_rho=0.9, res_density=0.1, input_scaling=0.7)
    # esn_classic.r_mat = r_mat

    # # Training: Using r_mat and target_u to find W_out
    # W_out = esn_classic.train_reservoir(target_u)

    # # Nonautonomous swarm forecasting
    # Y_nonaut = esn_classic.manual_forecast(r_mat_test)

    # # Autonomous swarm forecasting using esn classic architecture
    # # with parameters from lorenz_example
    # esn_classic.spinup(spinup_u)
    # esn_classic.set_reservoir_state(train_u)
    # esn_classic.train_reservoir(target_u)

    # # esn_classic.r = r_mat_test[:,0]
    # Y_esn = esn_classic.forecast(test_len)

    # # # Autonomous swarm forecasting using swarm dynamics as updating rule
    # # esn_swarm = swarm_esn(N=r_mat.shape[0],N_input=2, input_scaling=0.5, xs_init=xs[:,:,0], vs_init=vs[:,:,0], K_r=2.637,K_a=0.01129)
    # # esn_swarm.r_mat = r_mat
    # # esn_swarm.W_out = W_out # Training can be reused since it only depends on r_mat
    # # esn_swarm.s.x = xs[:,:,spinup_len+train_len-1]
    # # esn_swarm.s.v = vs[:,:,spinup_len+train_len-1]
    # # esn_swarm.r = esn_swarm.s.x.flatten()
    # # Y_swarm = esn_swarm.forecast(test_len)

    # # Observation esn forecasting
    # esn_obs = observation_esn(N=600,N_input=2, N_kernels=200, input_scaling=0.5, xs_init=xs[:,:,0], vs_init=vs[:,:,0], K_r=K_r,K_a=K_a)
    # esn_obs.spinup(spinup_u)
    # esn_obs.set_reservoir_state(train_u)
    # r_init_obs = esn_obs.r
    # esn_obs.train_reservoir(target_u)
    # #r_mat_test_obs = esn_obs.set_reservoir_state(test_u)
    # r_mat_test_obs = np.array([esn_obs.r_from_xv((xs[:,:,i],vs[:,:,i])) for i in range(spinup_len+train_len,spinup_len+train_len+test_len)]).T
    # esn_obs.r = r_init_obs
    # Y_obs = esn_obs.manual_forecast(r_mat_test_obs)


    # fig, ax1 = plt.subplots(1,1,layout='tight', figsize=(14,6))
    # ax1.set_xlabel('t')
    # ax1.set_ylabel('x')
    # ax1.plot(ts[-test_len:], test_u[0], color='k', label = 'Predator', zorder=2)
    # ax1.plot(ts[-test_len:], Y_nonaut[0], label='Direct', zorder =1 , linestyle='dashed')
    # #ax1.plot(ts[-test_len:], Y_esn[0])
    # # ax1.plot(ts[-test_len:], Y_swarm[0])
    # ax1.plot(ts[-test_len:], Y_obs[0], label='Obs. Layer',zorder =1 , linestyle='dashed')
    # ax1.legend(fontsize=24)
    
    # # ax2.plot(ts[-test_len:], test_u[1])
    # # ax2.plot(ts[-test_len:], Y_nonaut[1])
    # # ax2.plot(ts[-test_len:], Y_esn[1])
    # # # ax2.plot(ts[-test_len:], Y_swarm[1])
    # # ax2.plot(ts[-test_len:], Y_obs[1])

    # plt.show()
    # #plt.savefig('results/forecast_trajectory2.svg', format='svg', bbox_inches='tight')