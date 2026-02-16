import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt

np.random.seed(2428)

# ─────────────────────────────
# 1. Simulate data
# ─────────────────────────────
n = 200

Z1 = np.random.normal(0,1,n)
Z2 = np.random.binomial(1,0.5,n)
Z  = np.column_stack((Z1,Z2))
Zc = np.column_stack((np.ones(n),Z))

beta_cure = np.array([-1.5,-1.0,0.2])
pi = 1/(1+np.exp(-(Zc@beta_cure)))
cured = np.random.binomial(1,pi)

shape0 = 2
scale0 = 3

beta_add = np.array([0.15,-0.15])   # reduced for stability
eta = Z@beta_add

def H0(t):
    return (t/scale0)**shape0

# Generate uncured times
Ttrue = np.zeros(n)

for i in range(n):
    if cured[i]==1:
        Ttrue[i]=np.inf
        continue

    u = np.random.rand()
    target = -np.log(u)

    def H(t):
        return H0(t) + max(eta[i],-0.5)*t

    lo,hi = 1e-6,80
    sol = root(lambda x: H(x[0]) - target, [5])
    Ttrue[i]=max(sol.x[0],1e-6)

# censoring
C = np.random.exponential(10,n)
time = np.minimum(Ttrue,C)
delta = ((time==Ttrue)&np.isfinite(Ttrue)).astype(int)

# ─────────────────────────────
# 2. Counting processes
# ─────────────────────────────
time_points = np.sort(np.unique(time[delta==1]))
K = len(time_points)

N = np.zeros((n,K))
Y = np.zeros((n,K))

for i in range(n):
    for k in range(K):
        Y[i,k] = time[i]>=time_points[k]
        N[i,k] = delta[i]*(time[i]<=time_points[k])

Lambda_true = (time_points/scale0)**shape0

# ─────────────────────────────
# 3. Model pieces
# ─────────────────────────────
def G(x): return np.exp(x)/(1+np.exp(x))
def Gbar(x): return 1-G(x)

def Lambda_s(Lk,beta,t,i):
    return max(Lk + (Z[i]@beta)*t,1e-6)

def g(k,Lk,beta,gamma,i):
    t = 0 if k==0 else time_points[k-1]
    L = Lambda_s(Lk,beta,t,i)
    cure = Zc[i]@gamma
    return np.log(G(L-cure))-np.log(Gbar(cure))

def g_curl(Lambda,beta,gamma,i):
    Ti = time[i]
    idx = np.searchsorted(time_points,Ti)

    if idx==0:
        Lam = Lambda[0]
    elif idx>=K:
        Lam = Lambda[-1]
    else:
        t1,t2 = time_points[idx-1],time_points[idx]
        Lam = Lambda[idx-1] + (Lambda[idx]-Lambda[idx-1])*(Ti-t1)/(t2-t1)

    L = Lambda_s(Lam,beta,Ti,i)
    cure = Zc[i]@gamma
    return delta[i] + (1-delta[i])*Gbar(L-cure) - G(cure)

# ─────────────────────────────
# Estimating equations
# ─────────────────────────────
def U0(Lk,Lk1,beta,gamma,k):
    s=0
    for i in range(n):
        dN = N[i,k]-N[i,k-1] if k>0 else N[i,k]
        s += dN - Y[i,k]*(g(k+1,Lk,beta,gamma,i)-g(k,Lk1,beta,gamma,i))
    return s

def U1(beta,Lambda,gamma):
    r=np.zeros(2)
    for i in range(n):
        for k in range(K):
            dN = N[i,k]-N[i,k-1] if k>0 else N[i,k]
            r += Z[i]*(dN - Y[i,k]*(g(k+1,Lambda[k],beta,gamma,i)-g(k,Lambda[k-1] if k>0 else 0,beta,gamma,i)))
    return r

def U2(gamma,Lambda,beta):
    r=np.zeros(3)
    for i in range(n):
        r += Zc[i]*g_curl(Lambda,beta,gamma,i)
    return r

# ─────────────────────────────
# 4. Iterative solver
# ─────────────────────────────
Lambda = Lambda_true*1.1
beta   = beta_add*1.1
gamma  = beta_cure*1.1

damp = 0.3

for it in range(20):

    Lambda_new = np.zeros(K)

    for k in range(K):
        Lk1 = Lambda_new[k-1] if k>0 else 0

        sol = root(lambda x: U0(x[0],Lk1,beta,gamma,k),[Lambda[k]])
        val = max(sol.x[0],Lk1+1e-6)
        Lambda_new[k] = damp*val + (1-damp)*Lambda[k]

    Lambda = Lambda_new

    beta_new = root(lambda x: U1(x,Lambda,gamma),beta).x
    beta = damp*beta_new + (1-damp)*beta

    gamma_new = root(lambda x: U2(x,Lambda,beta),gamma).x
    gamma = damp*gamma_new + (1-damp)*gamma

    print(f"Iter {it+1}")
    print("beta:",beta)
    print("gamma:",gamma)

# ─────────────────────────────
# 5. Plot Λ
# ─────────────────────────────
plt.plot(time_points,Lambda,label="Estimated")
plt.plot(time_points,Lambda_true,"--",label="True")
plt.xlabel("t_k")
plt.ylabel("Lambda(t)")
plt.legend()
plt.show()