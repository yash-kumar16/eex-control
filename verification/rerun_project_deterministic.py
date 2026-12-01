"""Re-run the project's deterministic pipeline from its own code (model.py, control.py)
and compare with the shipped results/ files. No numba needed for these parts."""
import json, sys, time
import numpy as np
repo = sys.argv[1]
sys.path.insert(0, repo)
from model import survival, bessel_survival, eventual, escape, exact_one
from control import endpoint, optimise
from scipy.optimize import brentq

summ = json.load(open(f"{repo}/results/summary.json"))
ctrl = json.load(open(f"{repo}/results/control_summary.json"))
t0 = time.time()
t = np.r_[0, np.geomspace(1e-3, 1e6, 400)]
vals = dict(
    bessel_max_abs_error=float(np.max(abs(survival(2, t)[0] - bessel_survival(t)))),
    one_type_cdf_max_abs_error=float(np.max(abs(escape(1, .001, .5, t)[0] - exact_one(.001, .5, t)))),
    n5_baseline_median=brentq(lambda tt: survival(5, [tt])[0, 0] - .5, 1, 1e6),
    n2_survival_10_percent_time=brentq(lambda tt: bessel_survival(tt) - .1, 1, 1000),
    illustrative_n5_eventual=float(eventual(5, 1e-6, .5)[0]))
for k, v in vals.items():
    print(f"  {k:30s} rerun={v:.12g}  shipped={summ[k]:.12g}")
tau = np.geomspace(1e-8, 4, 600)
for r in summ["timing"]:
    n, mu = r["n"], r["mu"]
    p = escape(n, mu, .5, tau / np.sqrt(mu * .5))[0] / eventual(n, mu, .5)[0]
    e = float(np.max(abs(p - np.tanh(tau) ** (2 ** (1 - n)))))
    print(f"  timing n={n} mu={mu:g}: rerun={e:.10f} shipped={r['max_abs_error']:.10f}")
print("  control mesh (their optimise + endpoint):")
P = ctrl["parameters"]
for row in ctrl["mesh"]:
    m = row["segments"]
    u, objs, base = optimise(m, P["n"], P["mu"], P["ps"], P["T"], P["budget"], P["umax"])
    p = endpoint(u, P["n"], P["mu"], P["ps"], P["T"], rtol=2e-12, atol=1e-14)
    print(f"    m={m:2d}: rerun p={p:.15f} shipped={row['p']:.15f}  spread={max(objs)-min(objs):.1e}  "
          f"u={np.round(u,6).tolist() if m<=8 else '...'}")
for name, u in ctrl["schedules"].items():
    p = endpoint(np.asarray(u), P["n"], P["mu"], P["ps"], P["T"], rtol=2e-12, atol=1e-14)
    rp = {r['policy'].split(' (')[0]: r for r in ctrl['comparisons']}[name]['p']
    print(f"    policy {name:10s} rerun p={p:.15f} shipped={rp:.15f}")
print(f"  ({time.time()-t0:.0f}s)")
