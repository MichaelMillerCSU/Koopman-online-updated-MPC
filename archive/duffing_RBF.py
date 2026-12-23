import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scipy.io as scio
from scipy import optimize
import math
from scipy import linalg
import data_generate
from sympy import symbols, Matrix
from lmi_sdp import LMI_PD, LMI_NSD
import time
from sklearn.cluster import KMeans
from scipy.integrate import solve_ivp
from scipy.interpolate import griddata
from sklearn.metrics.pairwise import euclidean_distances


def rbf(X, cx):
    distx = euclidean_distances(X.reshape(-1,1).transpose(), cx)
    phix = np.power(distx, 2) * np.log(distx + 1e-4)
    return phix.transpose()

np.random.seed(101)

Nlift = 8
n = 2
m = 1

criterion = nn.MSELoss(reduction='sum')

N = 100
N_Traj = 100

data_generator = data_generate.generate(N, N_Traj)
X,Y,U = data_generator.duffing_generate();

kmeansx = KMeans(Nlift)
kmeansx.fit(X.transpose())
cx = kmeansx.cluster_centers_

print(X.shape)
print(Y.shape)
print(U.shape)

plt.figure()

plt.scatter(X[0, :], X[1, :], s=3)
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.show()

inputs_x = X
inputs_y = Y
inputs_u = U

batch = N
batch_size = N_Traj

batch = N
batch_size = N_Traj

PHIX = np.zeros((Nlift, 0))
PHIY = np.zeros((Nlift, 0))

for items in range(0, N * N_Traj):
    g_x = rbf(inputs_x[:, items], cx)
    g_x = np.reshape(g_x, (len(g_x), 1))

    g_x_prime = rbf(inputs_y[:, items], cx)
    g_x_prime = np.reshape(g_x_prime, (len(g_x_prime), 1))

    PHIX = np.concatenate((PHIX, g_x), axis = 1)
    PHIY = np.concatenate((PHIY, g_x_prime), axis = 1)

    persent = (items + 1) / (N * N_Traj) * 100
    print("\rCalculating dictionary of X and Y ： {:3}% ".format(persent), end="")

PHIY_U = np.concatenate((PHIX, inputs_u), axis = 0)
K_hat = PHIY @ np.linalg.pinv(PHIY_U)
A_hat = K_hat[0: Nlift, 0: Nlift]
B_hat = K_hat[0: Nlift, Nlift].reshape(-1, 1)
A = A_hat
B = B_hat
C = X @ np.linalg.pinv(PHIX)

# Plant dynamics
h = 0.05
fv = lambda t, x, u: np.array([2.0 * x[1, :], 2.0 * x[1, :] - 10.0 * x[0, :] ** 2.0 * x[1, :] - 0.8 * x[0, :] + u])

fd = lambda t, x, u: np.array([x[1, :], -0.5 * x[1, :] + x[0, :] - x[0, :] ** 3.0 + u])
f = fd
k1 = lambda t, x, u: np.array(f(t, x, u))
k2 = lambda t, x, u: np.array(f(t + h / 2.0, x + 0.5 * h * k1(t, x, u), u))
k3 = lambda t, x, u: np.array(f(t + h / 2.0, x + 0.5 * h * k2(t, x, u), u))
k4 = lambda t, x, u: np.array(f(t + h, x + h * k3(t, x, u), u))
f_update = lambda t, x, u: np.array(x + (h / 6.0) * (k1(t, x, u) + 2.0 * k2(t, x, u) + 2.0 * k3(t, x, u) + k4(t, x, u)))

np.random.seed(101)
X,Y,U = data_generator.duffing_generate();

inputs_x = torch.tensor(X)
inputs_y = torch.tensor(Y)
inputs_u = torch.tensor(U)

# MPC cost
def costFunction(uSequence, r , AB, C, x0, pastu, Np, Nc, d):
    logY = np.zeros((2, 0))
    uSequence = np.array(uSequence)
    i = 0
    n_x = x0.shape[0]

    for u in uSequence:
        u=np.reshape(u,(1,1))
        x_u = np.concatenate([x0, u])
        x_u = np.reshape(x_u, (n_x + 1, 1))
        x0 = AB @ x_u + d
        y = C @ x0

        y = np.reshape(y, (2, 1))
        y = y - np.array(r[:, i]).reshape(2, 1)
        if i == 0 :
            y = y ;
        logY = np.concatenate((logY, y), axis=1)
        i = i + 1

    for i in range (Nc, Np):
        u = np.array(uSequence[-1]).reshape((1,1))
        x_u = np.concatenate([x0, u])
        x_u = np.reshape(x_u, (n_x + 1, 1))
        x0 = AB @ x_u + d
        y = C @ x0
        y = np.reshape(y, (2, 1))
        y = y - np.array(r[:, i]).reshape(2, 1)

        logY = np.concatenate((logY, y), axis=1)
    delta_u = uSequence[1:] - uSequence[:-1]
    x0 = np.array(x0)
    x0 = np.reshape(x0, (len(x0), 1))
    x = x0.transpose()
    cost = 100 * np.sum(np.square(logY)) + 0.0001 * np.sum(np.square(uSequence))
    return cost
def solve_DARE(A, B, Q, R):
    """Solve the discrete algebraic Riccati equation."""
    X = Q
    maxiter = 500
    eps = 0.01

    for i in range(maxiter):
        Xn = A.T @ X @ A - A.T @ X @ B @ np.linalg.pinv(R + B.T @ X @ B) @ B.T @ X @ A + Q
        if (abs(Xn - X)).max()  < eps:
            X = Xn
            break
        X = Xn

    return Xn

def dlqr(A, B, Q, R):
    """Compute the discrete LQR gain (Bertsekas, p. 151)."""

    X = solve_DARE(A, B, Q, R)

    K = np.linalg.pinv(B.T @ X @ B + R) @ (B.T @ X @ A)

    return K

maxStep = 10000
tspan = h * np.arange(0, maxStep)

MPCHorizon=10
ControlHorizon = 10
pastRes=np.zeros((ControlHorizon));
pastRes_loc=np.zeros((ControlHorizon));
bounds=[(-2,2) for i in range(0,ControlHorizon)]
nx, nu = B.shape

logUloc = np.zeros((1, 0))
logU = np.zeros((1, 0))
logYR = np.zeros((maxStep, 0))
logX = np.zeros((2, 0))
logXloc = np.zeros((2, 0))
logXlift = np.zeros((8, 0))
logXLOClift = np.zeros((8, 0))
logR = np.zeros((2, 0))
init = np.array([-2.0, -2.0])
x0 = init

x_origin = np.array(init).reshape((2,1))
x_loc = np.array(init).reshape((2,1))

ctrb = np.zeros((Nlift, 0))

for i in range (A.shape[0]):
    ctrb_part = np.linalg.matrix_power(A, i) @ B
    ctrb = np.concatenate([ctrb, ctrb_part], axis=1)

Rank = np.linalg.matrix_rank(ctrb)

Q = 10*np.identity(Nlift)
R = 0.01
K_gain = dlqr(A,B,Q,R)
K_gain = np.reshape(K_gain, (1, 8))
P = solve_DARE(A, B, Q, R)
print(P)

# Regression data
Y_EX = PHIY
X_EX = PHIX
U_EX = inputs_u
XU_EX = PHIY_U
T_EX = []
A_error = []
B_error = []
C_error = []
u = 0.0
# Closed-loop simulation
for i in range(0,maxStep):
    r1 = [np.array(1.0) for j in range(i, i + MPCHorizon)]

    r1 = np.array(r1).reshape((1, MPCHorizon))
    r2 = np.zeros((1, MPCHorizon))
    r2 = np.array(r2).reshape((1, MPCHorizon))
    r = np.concatenate([r1, r2], axis=0)
    print("\nsteps : ", i)
    print("\nr : ",r[:, 0])
    x0 = rbf(x0, cx)
    xlift = x0
    xlift = np.reshape(xlift, (8, 1))
    logXlift = np.concatenate((logXlift, xlift), axis=1)

    x_init = x0
    AB = np.concatenate([A, B], axis=1)

    # Koopman MPC
    if i % 1 == 0:
        lamdaCostFunction=lambda x: costFunction(x,r,AB,C,x_init,u, MPCHorizon, ControlHorizon, np.zeros((8, 1)))
        result=optimize.minimize(lamdaCostFunction,pastRes,bounds=bounds)
        u=np.array(result.x[0]).reshape((1,1))
    print("\nu : ", u)
    yk = C @ (A @ x_init + B @ u);

    x_origin = np.array(f_update(0, x_origin, u))
    x_origin = np.array(x_origin)
    x_origin = x_origin.astype(float)
    x_origin = np.reshape(x_origin,(2, 1))
    ek = yk[0, 0] - x_origin[0, 0]
    x0 = x_origin
    logU = np.concatenate((logU, u), axis=1)
    logX = np.concatenate((logX, x_origin), axis=1)
    print("\nx_origin : ", x_origin)

    if i > 100:
        f = lambda t, x, u: np.array([x[1, :], -10.0 * 0.5 * x[1, :] + 2.0 * x[0, :] - 0.5 * x[0, :] ** 3.0 + u])

    pass
print('\n')

Aloc_d = A
Bloc_d = B
Cloc_d = C
Ap = A;
Bp = B
Cp = C
f = fd
x0 = init

t_sum = 0

for i in range(0,maxStep):
    r1 = [np.array(1.0) for j in range(i, i + MPCHorizon)]
    r1 = np.array(r1).reshape((1, MPCHorizon))
    r2 = np.zeros((1, MPCHorizon))
    r2 = np.array(r2).reshape((1, MPCHorizon))
    r = np.concatenate([r1, r2], axis=0)
    logR = np.concatenate([logR, np.array(r[:, 0]).reshape(2, 1)], axis=1)
    print("\nsteps : ", i)
    print("\nr : ",r[:, 0])
    x0 = rbf(x0, cx)
    xlift = x0
    xlift = np.reshape(xlift, (Nlift, 1))
    logXLOClift = np.concatenate((logXLOClift, xlift), axis=1)

    x_init = x0

    ABloc_d = np.concatenate((Aloc_d, Bloc_d), axis=1)
    lamdaCostFunction = lambda x: costFunction(x, r, ABloc_d, Cloc_d, x_init, 0.0, MPCHorizon, ControlHorizon,
                                               np.zeros((8, 1)))
    result_loc=optimize.minimize(lamdaCostFunction,pastRes_loc,bounds=bounds)

    u_loc=np.array(result_loc.x[0]).reshape((1,1))

    print("\nuloc : ", u_loc)

    x_loc = np.array(f_update(0, x_loc, u_loc))
    x_loc = np.array(x_loc)
    x_loc = x_loc.astype(float)
    x_loc = np.reshape(x_loc, (2, 1))
    x0 = x_loc
    logUloc = np.concatenate((logUloc, u_loc), axis=1)
    logXloc = np.concatenate((logXloc, x_loc), axis=1)

    print("\nx_loc : ", x_loc)

    ylift = x_loc
    ylift = rbf(ylift, cx)
    ylift = np.reshape(ylift, (Nlift, 1))

    # Update the Koopman model.

    X_EX = np.concatenate((X_EX, xlift), axis = 1)
    Y_EX = np.concatenate((Y_EX, ylift), axis = 1)
    U_EX = np.concatenate((U_EX, u_loc), axis = 1)
    XU_EX = np.concatenate((X_EX, U_EX), axis = 0)
    X = np.concatenate((X, x_loc), axis = 1)
    xlift_u = np.concatenate((xlift, u_loc), axis=0)

    t1 = time.time()

    K_A = Y_EX @ XU_EX.transpose()
    K_G = XU_EX @ XU_EX.transpose()
    inv_K_G = np.linalg.pinv(K_G)
    K_ext = K_A @ inv_K_G
    C_prev = X  @ np.linalg.pinv(X_EX)

    t1_end = time.time()
    t_sum = t_sum + t1_end - t1

    A_prev = K_ext[0: Nlift, 0: Nlift]
    B_prev = K_ext[0: Nlift, Nlift]
    B_prev = np.reshape(B_prev, (len(B_prev), m))

    T_EX.append(i * h)

    if i % 1 == 0:
        Ap = Aloc_d
        Bp = Bloc_d
        Cp = Cloc_d
        Aloc_d = A_prev
        Bloc_d = B_prev
        Cloc_d = C_prev
    print("A error: ", np.linalg.norm(Aloc_d - Ap, ord=2))
    print("B error: ", np.linalg.norm(Bloc_d - Bp, ord=2))
    print("C error: ", np.linalg.norm(Cloc_d - Cp, ord=2))
    A_error.append(np.linalg.norm((Aloc_d - Ap), ord=2))
    B_error.append(np.linalg.norm(Bloc_d - Bp, ord=2))
    C_error.append(np.linalg.norm(Cloc_d - Cp, ord=2))
    if i > 100:
        f = lambda t, x, u: np.array([x[1, :], -10.0 * 0.5 * x[1, :] + 2.0 * x[0, :] - 0.5 * x[0, :] ** 3.0 + u])

    pass
print('\n')

scio.savemat('DuffingPlotrealtime.mat', {'tspan': tspan,'logXLOClift': logXLOClift,'logXloc' : logXloc, 'logR':logR, 'logX':logX , 'T_EX': T_EX, 'A_error': A_error, 'A_error':A_error, 'B_error':B_error, 'C_error':C_error, 'tspan_pred':tspan_pred, 'X':X, 'test_Y':test_Y, 'marker_T':marker_T, 'marker_originX':marker_originX, 'test_X':test_X, 'decoder_X':decoder_X, 'marker_X':marker_X, 'Uplot':Uplot
})
print("\nKoopman算子更新总共时间：",t_sum)

plt.figure()
for i in range (0, 8):
    plt.plot(tspan, logXLOClift[i, :], label = "lifted trajectory %d"%(i + 1))
    plt.legend(loc="lower right")
plt.grid()
plt.xlabel('$t/s$')
plt.ylabel('Lifted $x$ ')
plt.ylim(-3, 3)

plt.figure()
plt.tight_layout()

plt.plot(tspan, logX[0, :], label = "output trajectory $y$ without online update",linewidth=3.0)
plt.legend(loc="lower right")

plt.plot(tspan, logXloc[0, :], label = "output trajectory $\hat{y}$ with online update",linewidth=3.0)
plt.plot(tspan, logR[0, :], label = "reference",linewidth=3.0, linestyle='--')
pltR = plt.legend(loc="lower right")
plt.grid()
plt.ylim(-2.5, 2.2)
plt.xlabel('$t/s$')
plt.ylabel('$y$')
plt.tight_layout()

plt.figure()

pltPhase, = plt.plot(logX[0, :], logX[1, :], label = "x_1 and x_2 phase plots ")
plt.legend(loc="lower right")
plt.grid()
plt.tight_layout()

plt.figure()
pltU, = plt.plot(tspan, logU.ravel(), label = "input $u$ without update ")
pltU, = plt.plot(tspan, logUloc.ravel(), label = "input $u$ with update ")
pltU, = plt.plot(tspan, 2.0 * np.ones(maxStep), linestyle = '--', color = 'black')
pltU, = plt.plot(tspan, -2.0 * np.ones(maxStep), linestyle = '--', color = 'black', label = "input bounds")

plt.legend(loc="lower right")
plt.grid()
plt.ylim(-2.3, 2.3)
plt.xlabel('$t/s$')
plt.ylabel('$u$')
plt.tight_layout()

plt.figure()

plt.plot(T_EX, A_error)

plt.grid()
plt.xlabel('$t/s$')
plt.ylabel('$(||A_{(k+1)} - A_k||_{2}^{2}) / A_k||_{2}^{2}$')
plt.tight_layout()

plt.figure()
plt.tight_layout()

pltMatrixErrorB, = plt.plot(T_EX, B_error)

plt.grid()
plt.xlabel('$t/s$')
plt.ylabel('$(||B_{(k+1)} - B_k||_{2}^{2}) / B_k||_{2}^{2}$')
plt.tight_layout()

plt.figure()
plt.tight_layout()

pltMatrixErrorC, = plt.plot(T_EX, C_error)

plt.grid()
plt.xlabel('$t/s$')
plt.ylabel('$(||C_{(k+1)} - C_k||_{2}^{2}) / C_k||_{2}^{2}$')
plt.tight_layout()

scio.savemat('RBF_Thinplate.mat', {"X_Collection_NO": logX, "X_Collection": logXloc, "U_Collection" : logU})

plt.show()
