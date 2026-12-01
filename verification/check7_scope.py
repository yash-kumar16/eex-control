"""Check 7: scope of the proof. The identity f(x) - Df(x)x = c1 + a x^2 never uses b, so the
front-loading theorem should also hold for a division rate beta != 1 (sub- or supercritical):
  a = beta(1-mu), b = 1 - beta + beta mu (1+ps)  (negative when supercritical),  c = beta mu ps.
"""
import numpy as np
from indep import solve_J_abc, front_loaded, random_feasible

rng = np.random.default_rng(77)
n, mu, ps, T, B, U, m = 3, 0.001, 0.5, 40.0, 4.0, 0.2, 40
R = random_feasible(rng, 2000, m, T, B, U)
uf = front_loaded(m, T, B, U)
for beta in [0.5, 1.0, 1.5, 3.0]:
    a, b, c = beta * (1 - mu), 1 - beta + beta * mu * (1 + ps), beta * mu * ps
    h = 0.02 / max(1.0, beta)
    J = solve_J_abc(np.vstack([uf, R, uf[::-1]]), n, a, b, c, T, h)
    print(f"beta={beta:3.1f} (b={b:+.4f}): J(front)={J[0]:.8f}  min J(2000 random)={J[1:-1].min():.8f}  "
          f"J(back-loaded)={J[-1]:.8f}  any random better than front? {bool(np.any(J[1:-1] < J[0] - 1e-12))}")
