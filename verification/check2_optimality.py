"""Check 2: the optimality theorem, tested numerically and independently.

A. switching weight w(s)=lambda.x is strictly increasing for arbitrary controls,
   and w' matches the closed form lambda.(c 1 + a x^2) (the proof's key identity)
B. adjoint gradient formula DJ[h] = -int w h  vs finite differences of J
C. generic optimiser (SLSQP, random starts, never started at the answer) on meshes
   where the switch time is NOT a mesh node (7, 13 segments) and where it is (40)
D. thousands of random feasible controls never beat the front-loaded bang-bang
E. random-parameter stress test of the theorem (n, mu, ps, T, U, B all random)
"""
import json, sys, time
import numpy as np
from scipy.optimize import minimize
from indep import solve_J, forward_backward, front_loaded, random_feasible

S = json.load(open(sys.argv[1]))["parameters"]
n, mu, ps, T, B, U = S["n"], S["mu"], S["ps"], S["T"], S["budget"], S["umax"]
rng = np.random.default_rng(20261201)


def simpson_segments(s, w, m):
    """Integral of w over each calendar segment (returned in calendar order)."""
    G = len(s) - 1; per = G // m; out = np.empty(m)
    H = s[1] - s[0]
    for r in range(m):
        seg = w[r * per:(r + 1) * per + 1]
        out[r] = H / 3 * (seg[0] + seg[-1] + 4 * seg[1:-1:2].sum() + 2 * seg[2:-1:2].sum())
    return out[::-1]        # remaining-time order -> calendar order


def adjoint_grad(u, n, mu, ps, T, h=0.01):
    s, x, lam, w, wdot = forward_backward([u], n, mu, ps, T, h)
    return float(x[0, -1, 0]), -simpson_segments(s, w[0], len(u))


# ---- A. monotone switching weight --------------------------------------------------
print("== A. switching weight w(s) for assorted controls (main parameters) ==")
m = 16
ctrls = np.vstack([np.zeros(m), np.full(m, B / T), front_loaded(m, T, B, U), front_loaded(m, T, B, U)[::-1],
                   random_feasible(rng, 6, m, T, B, U)])
s, x, lam, w, wdot = forward_backward(ctrls, n, mu, ps, T, 0.01)
J = solve_J(ctrls, n, mu, ps, T, 0.005)
for i in range(len(ctrls)):
    num_wdot = np.gradient(w[i], s, edge_order=2)
    rel = np.max(np.abs(num_wdot[2:-2] - wdot[i, 2:-2]) / np.abs(wdot[i, 2:-2]))
    print(f"  control {i}: w(0)={w[i,0]:.1e}  w(T)-J={w[i,-1]-J[i]:+.1e}  min dw={np.min(np.diff(w[i])):.3e} (>0)"
          f"  min lambda={lam[i].min():.2e}  max rel |w'_num - lambda.(c+a x^2)|={rel:.1e}")

# ---- B. gradient formula vs finite differences ---------------------------------------
print("\n== B. adjoint gradient vs central finite differences ==")
u0 = random_feasible(rng, 1, 16, T, B, U)[0]
J0, g = adjoint_grad(u0, n, mu, ps, T, 0.005)
hstep = 1e-6
E = np.eye(16) * hstep
Jp = solve_J(u0 + E, n, mu, ps, T, 0.005); Jm = solve_J(u0 - E, n, mu, ps, T, 0.005)
fd = (Jp - Jm) / (2 * hstep)
print(f"  max |adjoint - FD| = {np.max(np.abs(g-fd)):.2e}   (gradient magnitudes {np.min(np.abs(g)):.2e}..{np.max(np.abs(g)):.2e})")
print(f"  gradient strictly increasing in calendar index (more negative early):", bool(np.all(np.diff(g) > 0)))

# ---- C. generic optimiser on aligned and misaligned meshes ------------------------------
print("\n== C. SLSQP from random feasible starts (exact adjoint gradient) ==")
for m in [7, 13, 40]:
    dt = T / m; pred = front_loaded(m, T, B, U)
    Jpred = solve_J([pred], n, mu, ps, T, 0.005)[0]
    for start in range(3):
        x0 = random_feasible(rng, 1, m, T, B, U, kind=int(start % 3))[0]
        t0 = time.time()
        res = minimize(lambda u: adjoint_grad(u, n, mu, ps, T, 0.01), x0, jac=True, method="SLSQP",
                       bounds=[(0, U)] * m,
                       constraints=[{"type": "eq", "fun": lambda u: dt * u.sum() - B, "jac": lambda u: np.full(m, dt)}],
                       options={"ftol": 1e-14, "maxiter": 500})
        Jres = solve_J([res.x], n, mu, ps, T, 0.005)[0]
        print(f"  m={m:2d} start {start}: J(start)={solve_J([x0],n,mu,ps,T,0.01)[0]:.6f} -> J(opt)={Jres:.12f}  "
              f"J(front fill)={Jpred:.12f}  max|u_opt-front|={np.max(np.abs(res.x-pred)):.1e}  ({time.time()-t0:.1f}s, {res.nit} it)")
    if m != 40:
        print(f"         predicted discrete optimum (switch inside a segment): {np.round(pred,4)}")
Jstar = solve_J([[U, 0.0]], n, mu, ps, T, 0.005)[0]
print(f"  continuous optimum J* = {Jstar:.12f}; misaligned meshes cannot represent it, so their optimum is slightly higher")

# ---- D. random feasible controls --------------------------------------------------------
print("\n== D. random feasible controls vs front-loaded bang-bang (main parameters) ==")
m = 40
R = random_feasible(rng, 4000, m, T, B, U)
JR = solve_J(R, n, mu, ps, T, 0.02)
Jf = solve_J([front_loaded(m, T, B, U)], n, mu, ps, T, 0.02)[0]
print(f"  4000 random controls: min J = {JR.min():.10f}, J(front) = {Jf:.10f}, any better than front? {bool(np.any(JR < Jf - 1e-12))}")
print(f"  closest competitor exceeds J* by {JR.min()-Jf:.3e}")

# ---- E. random-parameter stress test -------------------------------------------------------
print("\n== E. random-parameter stress test of the theorem ==")
viol_J = viol_w = 0; worst_gap = np.inf; worst_dw = np.inf; nsets = 40; t0 = time.time()
opt_checks = []
for kset in range(nsets):
    nn = int(rng.integers(1, 7)); mmu = 10 ** rng.uniform(-4, 0); pps = rng.uniform(0.05, 1.0)
    TT = rng.uniform(2, 80); UU = 10 ** rng.uniform(-1.3, 0.5); kk = int(rng.integers(1, 40)); BB = UU * TT * kk / 40
    h = min(0.01, 0.05 / (1 + UU))
    uf = front_loaded(40, TT, BB, UU)
    Rr = random_feasible(rng, 300, 40, TT, BB, UU)
    Jall = solve_J(np.vstack([uf, Rr]), nn, mmu, pps, TT, h)
    gap = Jall[1:].min() - Jall[0]
    worst_gap = min(worst_gap, gap / max(Jall[0], 1e-300)); viol_J += int(gap < -1e-12)
    sw, xw, lw, ww, _ = forward_backward(np.vstack([uf, Rr[:10]]), nn, mmu, pps, TT, h * 2)
    dmin = np.min(np.diff(ww, axis=1)); worst_dw = min(worst_dw, dmin); viol_w += int(dmin <= 0)
    if kset < 8:   # generic optimiser from a random start on 20 segments (switch aligned when kk even)
        m2 = 20; dt2 = TT / m2; x0 = random_feasible(rng, 1, m2, TT, BB, UU, kind=0)[0]
        res = minimize(lambda u: adjoint_grad(u, nn, mmu, pps, TT, h * 2), x0, jac=True, method="SLSQP",
                       bounds=[(0, UU)] * m2,
                       constraints=[{"type": "eq", "fun": lambda u: dt2 * u.sum() - BB, "jac": lambda u: np.full(m2, dt2)}],
                       options={"ftol": 1e-15, "maxiter": 500})
        opt_checks.append((nn, mmu, pps, TT, UU, BB, float(np.max(np.abs(res.x - front_loaded(m2, TT, BB, UU)))) / UU))
print(f"  {nsets} random parameter sets x 300 random controls: violations J(random)<J(front): {viol_J}; "
      f"smallest relative gap {worst_gap:.2e}")
print(f"  w strictly increasing in all {nsets*11} (set, control) pairs: violations {viol_w}; smallest step {worst_dw:.2e}")
for (nn, mmu, pps, TT, UU, BB, dev) in opt_checks:
    print(f"   SLSQP n={nn} mu={mmu:.2e} ps={pps:.2f} T={TT:5.1f} U={UU:.3f} B={BB:6.2f}: max|u_opt-front|/U = {dev:.1e}")
print(f"  ({time.time()-t0:.0f}s)")
