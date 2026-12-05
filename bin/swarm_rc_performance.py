from reservoir import *
from swarm import *
import matplotlib.pyplot as plt

if __name__ == '__main__':
    filename = 'data/xv_Kr2.637_Ka0.01129.npz'
    #filename = 'data/xv_Kr0.4281_Ka0.01129.npz'
    #filename = 'data/xv_Kr1.438_Ka0.01129.npz'
    file = np.load(filename)

    ts = file['ts']
    xs = file['xs'].transpose(1,2,0) #[dim,N,t]
    vs = file['vs'].transpose(1,2,0)
    x_pred = file['x_pred'].T[:2,:xs.shape[2]]

    # Divide data into training and testing sets
    spinup_len = 200 
    train_len = 1800
    _, train_u, target_u, test_u = divide_input_data(x_pred,spinup_len,train_len)
    test_len = test_u.shape[-1]

    # The xy coordinates of the swarm are the states of the reservoir
    r_mat = xs.reshape(-1, xs.shape[2])[:,(spinup_len):(spinup_len+train_len)]
    r_mat_test = xs.reshape(-1, xs.shape[2])[:,(spinup_len+train_len-1):(spinup_len+train_len+test_len)]

    # Define echo state network (We only use this object to train and forecast)
    esn_classic = esn(N=r_mat.shape[0],N_input=2,res_rho=0.9, res_density=0.1,input_scaling=0.22534)
    esn_classic.r_mat = r_mat
    # Training: Using r_mat and target_u to find W_out
    W_out = esn_classic.train_reservoir(target_u)

    # Nonautonomous swarm forecasting
    Y_nonaut = esn_classic.manual_forecast(r_mat_test,test_len)

    # Autonomous swarm forecasting using esn classic architecture
    # with parameters from lorenz_example
    esn_classic.r = r_mat_test[:,0]
    Y_esn = esn_classic.forecast(test_len)

    # Autonomous swarm forecasting using swarm dynamics as updating rule
    esn_swarm = swarm_esn(N=r_mat.shape[0],N_input=2, xs_init=xs[:,:,0], vs_init=vs[:,:,0], K_r=2.637,K_a=0.01129)
    esn_swarm.r_mat = r_mat
    esn_swarm.W_out = W_out # Training can be reused since it only depends on r_mat
    esn_swarm.s.x = xs[:,:,spinup_len+train_len-1]
    esn_swarm.s.v = vs[:,:,spinup_len+train_len-1]
    esn_swarm.r = esn_swarm.s.x.flatten()
    Y_swarm = esn_swarm.forecast(test_len)



    fig, (ax1,ax2) = plt.subplots(2,1,layout='tight')
    ax1.plot(ts[-test_len:], test_u[0])
    ax1.plot(ts[-test_len:], Y_nonaut[0])
    ax1.plot(ts[-test_len:], Y_esn[0])
    ax1.plot(ts[-test_len:], Y_swarm[0])
    
    ax2.plot(ts[-test_len:], test_u[1])
    ax2.plot(ts[-test_len:], Y_nonaut[1])
    ax2.plot(ts[-test_len:], Y_esn[1])
    ax2.plot(ts[-test_len:], Y_swarm[1])

    plt.show()