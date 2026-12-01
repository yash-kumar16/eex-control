"""Check 4: large independent Monte Carlo (C thinning simulator) vs the backward ODE."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from math import erfc, sqrt
import numpy as np
from indep import solve_J, coeffs

BIN = "./mc_thinning"
S = json.load(open(sys.argv[1]))
P = S["parameters"]; n, mu, ps, T = P["n"], P["mu"], P["ps"], P["T"]
CHUNK = 500_000


def run_chunks(nn, mmu, pps, TT, ctrl, total, seed0):
    jobs = []
    k = 0
    while k * CHUNK < total:
        reps = min(CHUNK, total - k * CHUNK)
        jobs.append([BIN, str(nn), repr(mmu), repr(pps), repr(TT), str(reps), str(seed0 + 7919 * k), str(len(ctrl))]
                    + [repr(float(v)) for v in ctrl])
        k += 1
    with ThreadPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(lambda a: subprocess.run(a, capture_output=True, text=True, check=True).stdout, jobs))
    tot = np.sum([[int(v) for v in o.split()] for o in outs], axis=0)
    return dict(reps=int(tot[0]), marks=int(tot[1]), extinct=int(tot[2]), alive=int(tot[3]), capped=int(tot[4]), events=int(tot[5]))


def report(label, res, p):
    M, K = res["reps"], res["marks"]
    ph = K / M; se = sqrt(p * (1 - p) / M); z = (ph - p) / se
    print(f"  {label:34s} ODE={p:.6f}  MC={ph:.6f} ({K}/{M})  SE={se:.1e}  z={z:+.2f}  "
          f"95% CI=[{ph-1.96*sqrt(ph*(1-ph)/M):.5f},{ph+1.96*sqrt(ph*(1-ph)/M):.5f}]  capped={res['capped']}")
    return z


def exact_one_piecewise(ctrl, mmu, pps, TT):
    a, b0, c = coeffs(mmu, pps); m = len(ctrl); dt = TT / m; F = 0.0
    for j in range(m - 1, -1, -1):
        b = b0 + ctrl[j]; d = np.sqrt(b * b + 4 * a * c); r = 2 * c / (b + d)
        G0 = F - r; e = np.exp(-d * dt); F = r + G0 * e / (1 + (a * G0 / d) * (1 - e))
    return F


t0 = time.time()
print("== simulator validation on cases with independent answers ==")
c1 = [0.5, 0.0, 0.3, 0.1, 0.4]
report("n=1 mu=.05 T=10 (exact Riccati)", run_chunks(1, 0.05, 0.5, 10.0, c1, 2_000_000, 11), exact_one_piecewise(c1, 0.05, 0.5, 10.0))
c2 = [0.3, 0.0, 0.6, 0.1, 0.2]
report("n=3 mu=.02 T=15 (own RK4 ODE)", run_chunks(3, 0.02, 0.5, 15.0, c2, 2_000_000, 23),
       float(solve_J([c2], 3, 0.02, 0.5, 15.0, 0.005)[0]))

print("\n== project parameters (n=3, mu=0.001, ps=0.5, T=40) ==")
sched = {k: v for k, v in S["schedules"].items() if k != "optimised"}   # optimised == early exactly
assert S["optimised_equals_early"]
sizes = {"none": 2_000_000, "constant": 2_000_000, "early": 8_000_000, "late": 2_000_000}
zs = {}
for j, (name, ctrl) in enumerate(sched.items()):
    p = float(solve_J([ctrl], n, mu, ps, T, 0.005)[0])
    res = run_chunks(n, mu, ps, T, ctrl, sizes[name], 1000 + 100003 * j)
    zs[name] = report(name, res, p)
    print(f"      outcomes: extinct {res['extinct']/res['reps']:.4f}, alive at T {res['alive']/res['reps']:.4f}, "
          f"mean events/path {res['events']/res['reps']:.0f}")
print(f"\n({time.time()-t0:.0f}s)")
