"""Finite-horizon open-loop control of an abstract marked branching process.
All rates and times are dimensionless. No organism or treatment is modelled.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from model import shift


def endpoint(u,n=3,mu=.001,ps=.5,T=40.,grad=False,rtol=2e-9,atol=1e-11):
    """u in calendar order. Integrate backward in calendar time, with sensitivities."""
    u=np.asarray(u,dtype=float); m=len(u); dt=T/m
    a,b,c=1-mu,mu*(1+ps),mu*ps
    x=np.zeros(n); D=np.zeros((n,m))
    for j in range(m-1,-1,-1):
        d=u[j]
        if grad:
            def rhs(t,z):
                x=z[:n]; S=z[n:].reshape(n,m)
                dx=shift(x)+c-(b+d)*x-a*x*x
                DS=np.vstack((S[1:],np.zeros((1,m))))-(b+d+2*a*x)[:,None]*S
                DS[:,j]-=x
                return np.r_[dx,DS.ravel()]
            sol=solve_ivp(rhs,(0,dt),np.r_[x,D.ravel()],rtol=rtol,atol=atol,method='DOP853')
            x=sol.y[:n,-1]; D=sol.y[n:,-1].reshape(n,m)
        else:
            sol=solve_ivp(lambda t,x:shift(x)+c-(b+d)*x-a*x*x,(0,dt),x,rtol=rtol,atol=atol,method='DOP853')
            x=sol.y[:,-1]
        if not sol.success: raise RuntimeError(sol.message)
    return (float(x[0]),D[0]) if grad else float(x[0])


def front_fill(m,T=40.,budget=4.,umax=.2):
    """Analytic optimum on a uniform calendar mesh: umax on the earliest segments, one fractional
    segment where B/U falls inside a segment, zero afterwards (discrete form of the theorem)."""
    dt=T/m
    return np.clip((budget-np.arange(m)*dt*umax)/dt,0,umax)


def optimise(m=8,n=3,mu=.001,ps=.5,T=40.,budget=4.,umax=.2):
    """Generic SLSQP from five feasible starts. The analytic answer is deliberately NOT a start:
    uniform, back-loaded, a centred block, and two random convex mixtures of these."""
    dt=T/m; mean=budget/T; rng=np.random.default_rng(827)
    early=front_fill(m,T,budget,umax)
    late=early[::-1].copy()
    tt=(np.arange(m)+.5)*dt; half=budget/umax/2
    block=np.clip((np.minimum(tt+dt/2,T/2+half)-np.maximum(tt-dt/2,T/2-half))/dt,0,1)*umax
    starts=[np.full(m,mean),late,block]
    for _ in range(2):
        # convex mixtures are feasible
        w=rng.dirichlet(np.ones(3)); starts.append(sum(wi*s for wi,s in zip(w,starts[:3])))
    out=[]
    for x0 in starts:
        res=minimize(lambda u:endpoint(u,n,mu,ps,T,True),x0,jac=True,method='SLSQP',bounds=[(0,umax)]*m,
            constraints=[{'type':'eq','fun':lambda u:dt*u.sum()-budget,'jac':lambda u:np.full(m,dt)}],options={'ftol':1e-12,'maxiter':250})
        if not res.success or abs(dt*res.x.sum()-budget)>1e-8: raise RuntimeError(res.message)
        out.append(res)
    best=min(out,key=lambda r:r.fun)
    return best.x, [float(r.fun) for r in out], {'none':np.zeros(m),'constant':np.full(m,mean),'early':early,'late':late}
