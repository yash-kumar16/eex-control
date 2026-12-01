"""Dimensionless, synthetic multitype branching process; no biological calibration."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ive, kve


def shift(x):
    return np.r_[x[1:], 0.]


def survival(n, t, rtol=1e-10, atol=1e-12):
    t = np.asarray(t, float)
    return solve_ivp(lambda _, s: shift(s)-s*s, (0, t[-1]), np.ones(n),
                     t_eval=t, method='Radau', rtol=rtol, atol=atol).y


def bessel_survival(t):
    """S_1 for n=2; scaled modified Bessel functions avoid overflow."""
    q = 1+np.asarray(t, float)
    z = 2*np.sqrt(q)
    b = (ive(0,2)-ive(1,2))*np.exp(4)/(kve(0,2)+kve(1,2))
    r = b*np.exp(-2*z)
    return (ive(0,z)-r*kve(0,z))/(np.sqrt(q)*(ive(1,z)+r*kve(1,z)))


def eventual(n, mu, ps):
    a, b, c = 1-mu, mu*(1+ps), mu*ps
    x = np.zeros(n)
    for i in range(n-1,-1,-1):
        d = c+(x[i+1] if i+1<n else 0.)
        x[i] = 0. if d==0 else 2*d/(b+np.sqrt(b*b+4*a*d))
    return x


def escape(n, mu, ps, t, rtol=1e-10, atol=1e-12):
    """CDF of first marked successful birth; not time to observed establishment.
    Scale by equilibrium to maintain relative accuracy for small marking rates.
    """
    t=np.asarray(t,float)
    eq=eventual(n,mu,ps)
    if not np.any(eq): return np.zeros((n,len(t)))
    a,b,c=1-mu,mu*(1+ps),mu*ps
    return eq[:,None]*solve_ivp(lambda _,z:(shift(eq*z)+c-b*eq*z-a*(eq*z)**2)/eq,
        (0,t[-1]),np.zeros(n),t_eval=t,method='Radau',rtol=rtol,atol=atol).y


def exact_one(mu,ps,t):
    a,b,c=1-mu,mu*(1+ps),mu*ps
    t=np.asarray(t,float)
    if c==0:return np.zeros_like(t)
    d=np.sqrt(b*b+4*a*c); r=2*c/(b+d)
    return r*(-np.expm1(-d*t))/(1+(d-b)/(d+b)*np.exp(-d*t))
