"""Investigate the T=100 discrepancy: replicate with fresh seeds (per-chunk output),
and test neighbouring cases to see whether a bias grows with T or with n."""
import sys
from math import sqrt, erfc
import numpy as np
from indep import solve_J
import mc_lib

mc_lib.CHUNK = 500_000
exps = [("E1 n=3 mu=1e-3 T=100 (fresh seeds)", 3, 0.001, 100.0, 8_000_000, 31337),
        ("E2 n=3 mu=1e-3 T=40  none", 3, 0.001, 40.0, 6_000_000, 4242),
        ("E3 n=2 mu=1e-3 T=100", 2, 0.001, 100.0, 8_000_000, 9001)]
which = sys.argv[1:] or ["E1", "E2", "E3"]
for label, n, mu, T, M, seed in exps:
    if label.split()[0] not in which:
        continue
    p = float(solve_J([[0.0]], n, mu, 0.5, T, 0.005)[0])
    chunks = []
    for k in range(M // mc_lib.CHUNK // 2):     # two chunks at a time (2 cores)
        r = mc_lib.run_chunks(n, mu, 0.5, T, [0.0], 2 * mc_lib.CHUNK, seed + 104729 * k)
        chunks.append(r["marks"])
    K = sum(chunks); Mt = 2 * mc_lib.CHUNK * len(chunks); se = sqrt(p * (1 - p) / Mt)
    zc = [(c / (2 * mc_lib.CHUNK) - p) / sqrt(p * (1 - p) / (2 * mc_lib.CHUNK)) for c in chunks]
    print(f"{label}: ODE={p:.6f} MC={K/Mt:.6f} ({K}/{Mt}) z={(K/Mt-p)/se:+.2f} p2={erfc(abs((K/Mt-p)/se)/sqrt(2)):.3f}"
          f"  per-1M-block z: {np.round(zc,2).tolist()}", flush=True)
