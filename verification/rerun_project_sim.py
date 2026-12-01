"""Re-run the project's own simulators (control_sim.py / simulate.py) WITHOUT numba.

numba is not installed here, so a stub turns @njit into a no-op and the code runs as plain
Python. Inside numba, np.random.seed/exponential/randint/random reproduce NumPy's legacy
RandomState stream (same MT19937 init_genrand seeding, same transforms), so if the project's
published counts were produced by the shipped code, this should regenerate them exactly.

usage: rerun_project_sim.py <repo_dir> control <policy> | original <row_index>
"""
import json, sys, time, types
import numpy as np

repo, mode, arg = sys.argv[1], sys.argv[2], sys.argv[3]
fake = types.ModuleType("numba")
fake.njit = lambda f=None, **kw: f if callable(f) else (lambda g: g)
sys.modules["numba"] = fake
sys.path.insert(0, repo)

t0 = time.time()
if mode == "control":
    from control_sim import controlled_sim
    S = json.load(open(f"{repo}/results/control_summary.json"))
    names = list(S["schedules"])            # same insertion order as run_control.py
    j = names.index(arg)
    u = np.asarray(S["schedules"][arg], float)
    P = S["parameters"]
    st = controlled_sim(P["n"], P["mu"], P["ps"], P["T"], u, 100000, 8900 + j)
    K = int((st == 2).sum())
    rep = {r["policy"].split(" (")[0]: r for r in S["comparisons"]}[arg]
    print(f"control/{arg}: seed {8900+j}: rerun K={K}  published K={round(rep['mc']*1e5)}  "
          f"match={K == round(rep['mc']*1e5)}  ({time.time()-t0:.0f}s)")
else:
    import csv
    from simulate import simulate
    rows = list(csv.DictReader(open(f"{repo}/results/monte_carlo.csv")))
    k = int(arg); r = rows[k]
    n, mu, T = int(r["n"]), float(r["mu"]), float(r["T"])
    mu = 0 if mu == 0 else mu
    T = int(T) if float(T).is_integer() else T
    status, _, found = simulate(n, mu, 0.5, T, 15000, 1729 + k)
    K = int(np.sum(status == (1 if mu == 0 else 2)))
    print(f"original row {k} (n={n}, mu={mu}, T={T}): rerun K={K}  published K={r['successes']}  "
          f"match={K == int(r['successes'])}  ({time.time()-t0:.0f}s)")
