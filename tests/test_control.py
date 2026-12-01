import numpy as np
from control import endpoint,optimise
from model import escape

def test_zero_control():
    assert abs(endpoint(np.zeros(8))-escape(3,.001,.5,[40])[0,0])<1e-8

def test_gradient():
    u=np.linspace(.03,.17,6); p,g=endpoint(u,grad=True); h=1e-5
    for j in range(len(u)):
        v=np.zeros(len(u));v[j]=h
        fd=(endpoint(u+v)-endpoint(u-v))/(2*h)
        assert abs(fd-g[j])<1e-7

def test_constant_subdivision():
    assert abs(endpoint([.1])-endpoint([.1]*16))<1e-8

def test_budget_and_baselines():
    u,_,base=optimise(4)
    assert abs(10*u.sum()-4)<1e-8 and min(u)>=-1e-9 and max(u)<=.2+1e-9
    assert endpoint(u)<=min(endpoint(v) for k,v in base.items() if k!='none')+1e-9

def test_misaligned_mesh_front_fill():
    # B/U=20 is not a node of a 7-segment mesh: the theorem's discrete form predicts
    # [U,U,U,U/2,0,0,0]; the optimiser is not started at this answer.
    from control import front_fill
    u,objs,_=optimise(7)
    assert np.max(np.abs(u-front_fill(7)))<1e-6
    assert max(objs)-min(objs)<1e-10
    assert endpoint(u)>endpoint([.2,0.])-1e-12   # cannot beat the continuous optimum
