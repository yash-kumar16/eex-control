"""Check 6: finite-time conditional CDF vs the limit [tanh tau]^(2^(1-n)), independently.

Uses the singular-perturbation scaling of ASYMPTOTICS.md, F_i = q^{alpha_i} y_i(tau), tau = t sqrt(q):
  dy_i/dtau = q^{alpha_i - 1/2} [ y_{i+1} + q^{1-2 alpha_i} - b q^{-alpha_i} y_i - a y_i^2 ],  y_{n+1}=0
(the project instead normalises by the equilibrium and uses Radau in t).
"""
import json, sys
import numpy as np
from scipy.integrate import solve_ivp
from indep import eventual

summ = json.load(open(sys.argv[1]))
rep = {(r["n"], r["mu"]): r["max_abs_error"] for r in summ["timing"]}
ps = 0.5
tau_fine = np.geomspace(1e-8, 4, 600)
print(" n   mu      max grid error (mine / reported)    argmax tau   restricted error tau>=0.03")
for n in [2, 3, 4]:
    alpha = np.array([2.0 ** (-(n - i)) for i in range(n)])     # i=0..n-1 -> alpha_1..alpha_n
    for mu in [1e-3, 1e-7, 1e-11]:
        q = mu * ps; a, b = 1 - mu, mu * (1 + ps)
        pre = q ** (alpha - 0.5); forc = q ** (1 - 2 * alpha); damp = b * q ** (-alpha)
        def rhs(tau, y):
            nxt = np.r_[y[1:], 0.0]
            return pre * (nxt + forc - damp * y - a * y * y)
        sol = solve_ivp(rhs, (0, 4), np.zeros(n), method="BDF", t_eval=tau_fine, rtol=1e-11, atol=1e-13)
        G = q ** alpha[0] * sol.y[0] / eventual(n, mu, ps)[0]
        target = np.tanh(tau_fine) ** (2.0 ** (1 - n))
        err = np.abs(G - target)
        i_all = int(np.argmax(err))
        print(f" {n}  {mu:7.0e}   {err.max():.6f} / {rep[(n, mu)]:.6f}  diff {err.max()-rep[(n,mu)]:+.1e}"
              f"   {tau_fine[i_all]:.2e}        {err[tau_fine >= .03].max():.6f}")
        assert abs(err.max()-rep[(n,mu)]) < 1e-6
