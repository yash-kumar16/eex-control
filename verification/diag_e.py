"""Diagnose the two stress-test cases where SLSQP stopped away from the front-loaded control."""
import numpy as np
from scipy.optimize import minimize
from indep import solve_J, forward_backward, front_loaded, random_feasible


def simpson_segments(s, w, m):
    G = len(s) - 1; per = G // m; H = s[1] - s[0]; out = np.empty(m)
    for r in range(m):
        seg = w[r * per:(r + 1) * per + 1]
        out[r] = H / 3 * (seg[0] + seg[-1] + 4 * seg[1:-1:2].sum() + 2 * seg[2:-1:2].sum())
    return out[::-1]


cases = [dict(n=2, mu=3.59e-01, ps=0.43, T=71.4, U=1.278, B=77.54),
         dict(n=5, mu=8.65e-01, ps=0.44, T=40.8, U=2.087, B=38.35)]
rng = np.random.default_rng(5)
for cs in cases:
    n, mu, ps, T, U, B = cs.values()
    h = min(0.005, 0.02 / (1 + U)); m = 20; dt = T / m
    uf = front_loaded(m, T, B, U)
    def fg(u):
        s, x, lam, w, _ = forward_backward([u], n, mu, ps, T, h)
        return float(x[0, -1, 0]), -simpson_segments(s, w[0], m)
    x0 = random_feasible(rng, 1, m, T, B, U, kind=0)[0]
    res = minimize(fg, x0, jac=True, method="SLSQP", bounds=[(0, U)] * m,
                   constraints=[{"type": "eq", "fun": lambda u: dt * u.sum() - B, "jac": lambda u: np.full(m, dt)}],
                   options={"ftol": 1e-15, "maxiter": 500})
    Jf, gf = fg(uf); Jo = fg(res.x)[0]
    print(f"case {cs}")
    print(f"  SLSQP success={res.success} msg='{res.message}'")
    print(f"  J(front)={Jf:.17g}\n  J(SLSQP)={Jo:.17g}\n  J(SLSQP)-J(front)={Jo-Jf:.3e}")
    print(f"  u_front (calendar) = {np.round(uf,3)}")
    print(f"  u_SLSQP (calendar) = {np.round(res.x,3)}")
    print(f"  gradient at front, by calendar segment: {np.array2string(gf, precision=2)}")
    s, x, lam, w, _ = forward_backward([uf], n, mu, ps, T, h)
    print(f"  w(s) at s = T*[0.1,0.3,0.5,0.7,0.9,1.0]: {np.array2string(np.interp(T*np.array([.1,.3,.5,.7,.9,1]), s, w[0]), precision=3)}")
    # the late-calendar part of the control (small s) barely matters: quantify
    late = np.arange(m) >= m - 5
    print(f"  largest |gradient| on the last 5 calendar segments = {np.max(np.abs(gf[late])):.2e} vs first segment {abs(gf[0]):.2e}")
    # exact (strict) comparison in extended precision of the two controls
    JL = solve_J(np.vstack([uf, res.x]), n, mu, ps, T, h, dtype=np.longdouble)
    print(f"  longdouble: J(SLSQP)-J(front) = {float(JL[1]-JL[0]):.3e}\n")
