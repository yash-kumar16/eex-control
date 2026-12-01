"""Check 5: baseline and earlier-results numbers, recomputed independently."""
import csv, json, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import iv, kv
from indep import solve_J, eventual, riccati_one

RES = sys.argv[1]
summ = json.load(open(f"{RES}/summary.json"))

# ---- two-type exact survival (paper's Sec. 4.1 formula, unscaled Bessel functions) --------
cB = (iv(0, 2) - iv(1, 2)) / (kv(0, 2) + kv(1, 2))
def S12(t):
    tau = np.sqrt(1 + t)
    return (iv(0, 2 * tau) - cB * kv(0, 2 * tau)) / (tau * (iv(1, 2 * tau) + cB * kv(1, 2 * tau)))

t10 = brentq(lambda t: S12(t) - 0.1, 1, 1000, xtol=1e-14, rtol=1e-15)
print(f"n=2 time to 10% survival: mine {t10:.10f}  reported {summ['n2_survival_10_percent_time']:.10f}")

# same quantity from the ODE with an explicit integrator (different from the project's Radau)
def surv_rhs(t, S):
    r = -S * S; r[:-1] += S[1:]; return r
ev = lambda t, S: S[0] - 0.1; ev.terminal = True
sol = solve_ivp(surv_rhs, (0, 1000), np.ones(2), method="DOP853", rtol=1e-13, atol=1e-15, events=ev)
print(f"   via DOP853 ODE event: {sol.t_events[0][0]:.10f}")

# ---- five-type median ------------------------------------------------------------------
for meth in ["LSODA", "DOP853"]:
    ev5 = lambda t, S: S[0] - 0.5; ev5.terminal = True
    sol = solve_ivp(surv_rhs, (0, 2e5), np.ones(5), method=meth, rtol=1e-12, atol=1e-14, events=ev5)
    print(f"n=5 median survival time ({meth}): {sol.t_events[0][0]:.6f}   reported {summ['n5_baseline_median']:.6f}")

# max |ODE - Bessel| on the project's grid, using an independent explicit solver
t = np.r_[0, np.geomspace(1e-3, 1e6, 400)]
sol = solve_ivp(surv_rhs, (0, t[-1]), np.ones(2), method="LSODA", t_eval=t, rtol=1e-12, atol=1e-14)
big = 2 * np.sqrt(1 + t) > 600            # unscaled Bessel overflows for huge arguments; use asymptotic ratio there
ref = np.where(big, np.nan, S12(np.where(big, 0, t)))
print(f"n=2 ODE(LSODA) vs Bessel: max abs diff {np.nanmax(np.abs(sol.y[0]-ref)):.2e} on {np.sum(~big)} of 401 points "
      f"(project reports {summ['bessel_max_abs_error']:.2e} using scaled Bessel)")

# ---- one-type marked CDF check ----------------------------------------------------------
x1 = solve_J  # placeholder to show we use our own solver below
mu, ps = 0.001, 0.5
Tg = np.r_[0, np.geomspace(1e-3, 1e6, 400)]
def F_rhs(tt, F, n=1):
    a, b, c = 1 - mu, mu * (1 + ps), mu * ps
    r = c - b * F - a * F * F; r[:-1] += F[1:]; return r
sol = solve_ivp(F_rhs, (0, Tg[-1]), np.zeros(1), method="LSODA", t_eval=Tg, rtol=1e-12, atol=1e-16)
print(f"one-type CDF, LSODA vs exact Riccati: max abs {np.max(np.abs(sol.y[0]-riccati_one(mu,ps,0.0,Tg))):.2e}"
      f" (project reports {summ['one_type_cdf_max_abs_error']:.2e})")
print(f"illustrative n=5 eventual x1(mu=1e-6): mine {eventual(5,1e-6,.5)[0]:.15f} reported {summ['illustrative_n5_eventual']:.15f}")

# ---- monte_carlo.csv: analytic column and z-scores ------------------------------------------
print("\nmonte_carlo.csv rows: analytic value recomputed with own RK4, z recomputed from counts")
rows = list(csv.DictReader(open(f"{RES}/monte_carlo.csv")))
for r in rows:
    n_, mu_, T_, N, K = int(r["n"]), float(r["mu"]), float(r["T"]), int(r["trials"]), int(r["successes"])
    if mu_ == 0:
        p = 1 / (1 + T_) if n_ == 1 else float(S12(T_))
    else:
        p = float(solve_J([[0.0]], n_, mu_, 0.5, T_, 0.005)[0])
    z = (K / N - p) / np.sqrt(p * (1 - p) / N)
    print(f"  n={n_} mu={mu_:<6} T={T_:<5g} p_mine={p:.12f} p_rep={float(r['analytic']):.12f} "
          f"diff={p-float(r['analytic']):+.1e}  z_mine={z:+.3f} z_rep={float(r['z']):+.3f}")
zs = np.array([float(r["z"]) for r in rows])
from math import erfc, sqrt
pmin = erfc(3.0386 / sqrt(2))
print(f"  sum z^2 = {np.sum(zs**2):.2f} on 10 df; P(|z|>=3.04) single test = {pmin:.4f}; "
      f"P(at least one of 10) = {1-(1-pmin)**10:.3f}")
rep = json.load(open(f"{RES}/replication.json"))
p = float(solve_J([[0.0]], 3, 0.001, 0.5, 100.0, 0.005)[0])
print(f"replication: p_mine={p:.12f} reported={rep['analytic']:.12f}; z={(rep['successes']/rep['trials']-p)/np.sqrt(p*(1-p)/rep['trials']):+.4f}"
      f" (reported {rep['z']:+.4f})")
pooled_K = rep["successes"] + 5554; pooled_N = rep["trials"] + 15000
print(f"   pooled original+repeat: {pooled_K}/{pooled_N}={pooled_K/pooled_N:.5f}, z={(pooled_K/pooled_N-p)/np.sqrt(p*(1-p)/pooled_N):+.3f}")
