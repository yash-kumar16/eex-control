"""Exact event simulation for piecewise constant abstract removal rates."""
import numpy as np
from numba import njit

@njit
def controlled_sim(n,mu,ps,T,u,reps,seed,cap=1000000):
    np.random.seed(seed)
    m=len(u); dt=T/m; status=np.zeros(reps,np.int64)
    for j in range(reps):
        z=np.zeros(n,np.int64); z[0]=1; N=1; t=0.; seg=0
        for e in range(cap):
            if N==0 or seg==m: break
            rate=2.+u[seg]
            wait=np.random.exponential(1/(rate*N))
            if t+wait >= (seg+1)*dt:
                t=(seg+1)*dt; seg+=1
                continue
            t+=wait
            r=np.random.randint(N); i=0
            while r>=z[i]: r-=z[i]; i+=1
            q=np.random.random()*rate
            if q<1.:
                if np.random.random()<mu:
                    if np.random.random()<ps: status[j]=2; break
                else: z[i]+=1; N+=1
            elif q<2.:
                z[i]-=1
                if i+1<n: z[i+1]+=1
                else: N-=1
            else: z[i]-=1; N-=1
        else: status[j]=3
    return status
