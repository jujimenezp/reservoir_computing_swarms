import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

if __name__ == '__main__':
    K_rs = np.logspace(-3,2,20)
    K_as = np.logspace(-3,2,20)
    K_rs = K_rs[::2]
    K_as = K_as[::2]

    K_r = K_rs[0]
    K_a = K_as[2]

    # Cs = []
    # for K_a in K_as:
    #     for K_r in K_rs:

    data1 = np.load(f'data/long_forecasts/Y_Kr{K_r:.4g}_Ka{K_a:.4g}.npz')
    data2 = np.load(f'data/long_forecasts2/Y_Kr{K_r:.4g}_Ka{K_a:.4g}.npz')

    r1 = data1['r_mat_train_obs']
    r2 = data2['r_mat_train_obs']
    assert r1.shape == r2.shape
    N,t = r2.shape

    r1 -= np.mean(r1,axis=1, keepdims=True)
    r2 -= np.mean(r2,axis=1, keepdims=True)

    # C_xx = (r1@r1.T / t) + 1e-9*np.identity(N)

    # eigvals, Q = np.linalg.eigh(C_xx)

    # # Project onto eigenbasis
    # r1_proj = Q.T @ r1

    # # Whiten in eigenbasis
    # r1o_test = r1_proj / np.sqrt(eigvals[:, None])

    # # Check whitened covariance
    # C1_test = r1o_test @ r1o_test.T / t

    # print("Whitened covariance eigenvalues:",
    #     np.linalg.eigvalsh(C1_test)[[0, -1]])

    # print("Maximum deviation from identity:",
    #     np.linalg.norm(C1_test - np.eye(N)))


    # T = Q @ np.diag(1/np.sqrt(eigvals)) @ Q.T
    # C1_check = T @ (r1 @ r1.T / t) @ T

    # r1o = T @ r1
    # r2o = T @ r2

    # C_ss = r1o@r2o.T / t
    # eigvals_ss = np.linalg.eigvals(C_ss).real

    # C1o = r1o @ r1o.T / t
    # C2o = r2o @ r2o.T / t

    # print("Maximum difference:",
    # np.max(np.abs(C1_check - C1o)))

    # print("Eigenvalues:",
    #     np.linalg.eigvalsh(C1_check)[[0, -1]])

    # print("Replica 1 covariance eigenvalues:",
    #     np.linalg.eigvalsh(C1o)[[0,-1]])


    # print("Condition number of C_xx:",
    #     eigvals.max()/eigvals.min())

    # print("Cross covariance eigenvalues:",
    #     np.linalg.eigvals(C_ss))

    # SVD of centered first-replica trajectory
    U, s, Vt = np.linalg.svd(r1, full_matrices=False)

    # Numerical rank threshold
    tol = np.finfo(float).eps * max(r1.shape) * s.max()
    print('Tolerance: ', tol)
    print('Time steps: ', t)
    mask = s > tol

    U = U[:, mask]
    s = s[mask]
    Vt = Vt[mask, :]

    # Whiten both replicas using the same transformation
    r1o = np.sqrt(t) * Vt
    r2o = np.sqrt(t) * (U.T @ r2) / s[:, None]
    print(r2o.shape)

    # Verify whitening
    C1o = r1o @ r1o.T / t

    print("Effective dimension:", len(s))
    print("Whitening error:",
        np.linalg.norm(C1o - np.eye(len(s))))

    # Cross covariance
    C_ss = r1o @ r2o.T / t

    eigvals_ss = np.linalg.eigvals(C_ss)

    print("Replica 2 eigenvalues:",
        np.linalg.eigvalsh(r2o)[[0,-1]])

    print("C_ss eigenvalues:",
            np.linalg.eigvalsh(C_ss)[[0,-1]])

    print(f'Capacity: {np.sum(eigvals_ss)}')
    fig,ax = plt.subplots(1,1,layout='tight')
    ax.plot(eigvals_ss)
    plt.show()

    #         Cs.append(np.sum(eigvals_ss))

    # Cs = np.array(Cs).reshape(len(K_rs),len(K_as))

    # fig,ax = plt.subplots(1,1,layout='tight')
    # sns.heatmap(Cs, ax=ax, cmap='viridis', cbar_kws={'label': 'Consistent Capacity'})
    # print(np.max(Cs))
    # ax.invert_yaxis()
    # ax.set_xlabel(r'$K_r$')
    # ax.set_ylabel(r'$K_a$', rotation=0, labelpad=15)
    # plt.show()
