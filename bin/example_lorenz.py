from reservoir import *
import matplotlib.pyplot as plt
import h5py

# Initialize echo state network
esn = esn(N=500, res_rho=0.9, res_density=0.1)

# # Get Lorenz data and split into spinup, training, and predicting sets
# ts =np.load('data/xv_Kr0.001_Ka0.001.npz')['ts'] 
# u= np.load('data/xv_Kr0.001_Ka0.001.npz')['x_pred'].T

with h5py.File('data/lorenz_trajectory.h5', 'r') as f:
    u = f['u'][...].T
    ts = f['ts'][...]

spinup_len = 200
train_len = 5000
test_len = 1000

spinup_u, train_u, target_u, test_u = divide_input_data(u, spinup_len, train_len, test_len)


# Prepare, train, and forecast with esn
esn.spinup(spinup_u)
r_mat = esn.set_reservoir_state(train_u)
esn.train_reservoir(target_u)
Y = esn.forecast(test_len)

# fig, ax = plt.subplots(1,1,subplot_kw={'projection': '3d'})
# ax.plot(u[0,:],u[1,:],u[2,:])
# plt.show()

fig, (ax1,ax2,ax3) = plt.subplots(3,1,layout='tight')
ax1.plot(ts[:test_len],test_u[0,:])
ax1.plot(ts[:test_len],Y[0,:])

ax2.plot(ts[:test_len],test_u[1,:])
ax2.plot(ts[:test_len],Y[1,:])

ax3.plot(ts[:test_len],test_u[2,:])
ax3.plot(ts[:test_len],Y[2,:])

plt.show()
