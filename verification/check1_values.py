"""Check 1: recompute every reported control probability with the independent solver."""
import json, sys
import numpy as np
from indep import solve_J, riccati_one, coeffs, eventual, front_loaded

summary_path = sys.argv[1]
S = json.load(open(summary_path))
P = S["parameters"]
n, mu, ps, T, B, U = P["n"], P["mu"], P["ps"], P["T"], P["budget"], P["umax"]

# ---- 1. validate the solver on cases with closed forms -------------------------
print("== solver validation against exact one-type Riccati solutions ==")
for u in [0.0, 0.1, 0.2]:
    num = solve_J([[u] * 8], 1, mu, ps, T, h_target=0.005)[0]
    ex = riccati_one(mu, ps, u, T)
    print(f"  n=1 constant u={u}: RK4={num:.15f} exact={float(ex):.15f} diff={num-ex:.2e}")

def exact_one_piecewise(ctrl, mu, ps, T):
    """Compose exact Riccati flows over calendar segments in reverse (remaining time)."""
    a, b0, c = coeffs(mu, ps)
    m = len(ctrl); dt = T / m; F = 0.0
    for j in range(m - 1, -1, -1):
        b = b0 + ctrl[j]; d = np.sqrt(b * b + 4 * a * c); r = 2 * c / (b + d)
        G0 = F - r; e = np.exp(-d * dt)
        F = r + G0 * e / (1 + (a * G0 / d) * (1 - e))
    return F

rng = np.random.default_rng(1)
for trial in range(3):
    ctrl = rng.random(16) * 0.3
    num = solve_J([ctrl], 1, mu, ps, T, h_target=0.005)[0]
    ex = exact_one_piecewise(ctrl, mu, ps, T)
    print(f"  n=1 random piecewise control #{trial}: diff={num-ex:.2e}")
# reversal check: an asymmetric control and its mirror must differ, and agree with exact composition
ctrl = np.r_[np.full(8, 0.2), np.zeros(8)]
print("  n=1 early  vs exact:", f"{solve_J([ctrl],1,mu,ps,T,0.005)[0]-exact_one_piecewise(ctrl,mu,ps,T):.2e}",
      " late vs exact:", f"{solve_J([ctrl[::-1]],1,mu,ps,T,0.005)[0]-exact_one_piecewise(ctrl[::-1],mu,ps,T):.2e}")

# ---- 2. the five reported policies ------------------------------------------------
print("\n== reported policy probabilities (n=3) ==")
sched = {k: np.asarray(v, float) for k, v in S["schedules"].items()}
names = list(sched)
ctrls = np.array([sched[k] for k in names])
J1 = solve_J(ctrls, n, mu, ps, T, h_target=0.01)
J2 = solve_J(ctrls, n, mu, ps, T, h_target=0.005)
JL = solve_J(ctrls, n, mu, ps, T, h_target=0.0025, dtype=np.longdouble)
rich = J2 + (J2 - J1) / 15.0
rep = {r["policy"].split(" (")[0]: r for r in S["comparisons"]}
for i, k in enumerate(names):
    print(f"  {k:10s} reported={rep[k]['p']:.15f}  mine(longdouble,h=.0025)={float(JL[i]):.15f}"
          f"  diff={rep[k]['p']-float(JL[i]):+.2e}  RK4 step-halving err est={abs(J2[i]-J1[i])/15:.1e}")

# continuous-time optimum, represented exactly (switch at B/U on a node of a 2-segment mesh)
sw = B / U
assert abs(sw - T / 2) < 1e-12, "parameters put the switch at T/2 here"
Jstar = float(solve_J([[U, 0.0]], n, mu, ps, T, h_target=0.0025, dtype=np.longdouble)[0])
print(f"  analytic bang-bang u*=U on [0,{sw:g}]  J*={Jstar:.15f}")
for row in S["mesh"]:
    print(f"  mesh m={row['segments']:2d} reported p={row['p']:.15f} diff to J*={row['p']-Jstar:+.1e}"
          f" budget={row['budget']!r} spread={row['multistart_spread']:.1e}")
ps_mesh = [r["p"] for r in S["mesh"] if r["switch_on_node"]]
print(f"  max-min over aligned meshes = {max(ps_mesh)-min(ps_mesh):.3e}  (README claims < 6e-14)")
print("  note: B/U =", sw, "is a node of the aligned meshes (4,8,16,32); misaligned meshes differ")

# ---- 3. effort / budget of each schedule -------------------------------------------
print("\n== budgets ==")
for k in names:
    print(f"  {k:10s} effort = {T/len(sched[k])*sched[k].sum():.15g}  max u={sched[k].max()}  min u={sched[k].min()}")

# ---- 4. headline ratio ------------------------------------------------------------
red = 1 - rep["early"]["p"] / rep["constant"]["p"]
print(f"\n== relative reduction optimised vs constant = {100*red:.4f}% (README: 54.34%)")
print(f"   vs no control: {100*(1-rep['early']['p']/rep['none']['p']):.2f}%, late vs constant: "
      f"{100*(rep['late']['p']/rep['constant']['p']-1):+.2f}%")

# ---- 5. z-scores ---------------------------------------------------------------------
print("\n== Monte Carlo z-scores recomputed from reported counts ==")
zs = []
for k in names:
    r = rep[k]; p, mc, N = r["p"], r["mc"], r["trials"]
    K = round(mc * N); se = np.sqrt(p * (1 - p) / N); z = (K / N - p) / se; zs.append(z)
    print(f"  {k:10s} K={K:6d}/{N}  z={z:+.4f} (reported {r['z']:+.4f})")
chi2 = float(np.sum(np.square(zs)))
print(f"  sum z^2 over {len(names)} distinct policies = {chi2:.3f}")

# ---- 6. stationary limit sanity ------------------------------------------------------
xe = eventual(n, mu, ps)
print(f"\n== stationary x(inf) = {xe},  J(none,T=40)={float(JL[names.index('none')]):.6f} < x1(inf) ok:",
      float(JL[names.index('none')]) < xe[0])
