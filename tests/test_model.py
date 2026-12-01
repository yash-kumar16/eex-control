import numpy as np
from model import survival,bessel_survival,eventual,escape,exact_one,shift


def test_published_baseline():
    t=np.r_[0,np.geomspace(.001,1e6,150)]
    assert np.max(abs(survival(1,t)[0]-1/(1+t)))<1e-8
    assert np.max(abs(survival(2,t)[0]-bessel_survival(t)))<1e-8


def test_stationary_residual():
    for n in range(1,6):
        for mu in [1e-12,1e-6,.01,1.]:
            for ps in [0.,.3,1.]:
                x=eventual(n,mu,ps)
                assert np.all((x>=0)&(x<=1+1e-12))
                assert np.max(abs(shift(x)+mu*ps-mu*(1+ps)*x-(1-mu)*x*x))<1e-12


def test_zero_and_one_type():
    t=np.r_[0,np.geomspace(.01,1e4,80)]
    assert np.all(escape(3,0,.5,t)==0)
    assert np.all(escape(3,.1,0,t)==0)
    for mu in [1e-6,.01,1.]:
        assert np.max(abs(escape(1,mu,.5,t)[0]-exact_one(mu,.5,t)))<1e-9


def test_finite_cdf():
    t=np.r_[0,np.geomspace(.001,1e4,200)]
    x=escape(4,.001,.5,t)
    assert np.min(np.diff(x,axis=1))>=-1e-9
    assert np.max(x-eventual(4,.001,.5)[:,None])<1e-8
    assert np.max(abs(x[:,-1]-eventual(4,.001,.5)))<1e-8


def test_rare_mark_exponents():
    # Direct logarithmic finite differences of exact recursion; not MC fits.
    for n in range(1,6):
        slope=np.log(eventual(n,1e-18,.5)[0]/eventual(n,1e-20,.5)[0])/np.log(100)
        assert abs(slope-2**(-n))<1e-5


def test_timing_grid_resolves_initial_layer():
    # the maximum CDF error must lie strictly inside the scaled-time grid, not at its edge
    from timing import TAU, conditional_cdf
    for n, mu in [(4, 1e-11), (3, 1e-7)]:
        err = np.abs(conditional_cdf(n, mu, .5, TAU) - np.tanh(TAU) ** (2 ** (1 - n)))
        k = int(np.argmax(err))
        assert 0 < k < len(TAU) - 1 and TAU[k] < 0.03
