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

dt = ts[1]-ts[0]
print(dt)
spinup_len = 100
train_len = 3100
test_len = 500

spinup_u, train_u, target_u, test_u = divide_input_data(u, spinup_len, train_len, test_len)
target_time = 0.8
target_u = u[:,(spinup_len+int(target_time/dt)):(spinup_len+train_len+int(target_time/dt))]
test_u = u[:,(spinup_len+train_len -1 + int(target_time/dt)):(spinup_len+train_len+test_len-1+int(target_time/dt))]

# # Prepare, train, and forecast with esn
esn.spinup(spinup_u)
r_mat = esn.set_reservoir_state(train_u)
esn.train_reservoir(target_u)
#Y = esn.forecast(test_len)

# Nonautonomous forecast
esn.r = r_mat[:,-2]
r_mat_test = esn.set_reservoir_state(u[:,(spinup_len+train_len-1):(spinup_len+train_len+test_len-1)])
Y = esn.manual_forecast(r_mat_test)

# fig, ax = plt.subplots(1,1,subplot_kw={'projection': '3d'})
# ax.plot(u[0,:],u[1,:],u[2,:])
# plt.show()

np.savez('data/example_lorenz.npz', ts=ts[:test_len], Y=Y, test_u=test_u)

fig, (ax1,ax2,ax3) = plt.subplots(3,1,layout='tight')
ax1.plot(ts[:test_len],test_u[0,:])
ax1.plot(ts[:test_len],Y[0,:])

ax2.plot(ts[:test_len],test_u[1,:])
ax2.plot(ts[:test_len],Y[1,:])

ax3.plot(ts[:test_len],test_u[2,:])
ax3.plot(ts[:test_len],Y[2,:])

plt.show()
