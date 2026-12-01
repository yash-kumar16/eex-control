"""Exact event simulation up to a fixed horizon or explicit event cap."""
import numpy as np
from numba import njit

@njit
def simulate(n,mu,ps,T,reps,seed,cap=200000):
    np.random.seed(seed)
    # status: 0 extinct/no marked birth; 1 alive at T/no marked birth;
    # 2 marked birth; 3 unresolved (event cap reached).
    status=np.zeros(reps,np.int64); times=np.full(reps,np.nan); founders=np.full(reps,-1,np.int64)
    for j in range(reps):
        z=np.zeros(n,np.int64); z[0]=1; N=1; t=0.
        for e in range(cap):
            if N==0: break
            t+=np.random.exponential(1/(2*N))
            if t>T: status[j]=1; break
            r=np.random.randint(N); i=0
            while r>=z[i]:
                r-=z[i]; i+=1
            if np.random.random()<.5:
                if np.random.random()<mu:
                    if np.random.random()<ps:
                        status[j]=2; times[j]=t; founders[j]=i+1; break
                else:
                    z[i]+=1; N+=1
            else:
                z[i]-=1
                if i+1<n:z[i+1]+=1
                else:N-=1
        else: status[j]=3
    return status,times,founders
