"""Shared helper: run the C thinning simulator in parallel chunks with distinct seeds."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BIN = "./mc_thinning"
CHUNK = 500_000


def run_chunks(nn, mmu, pps, TT, ctrl, total, seed0, workers=2):
    jobs, k = [], 0
    while k * CHUNK < total:
        reps = min(CHUNK, total - k * CHUNK)
        jobs.append([BIN, str(nn), repr(mmu), repr(pps), repr(TT), str(reps), str(seed0 + 7919 * k), str(len(ctrl))]
                    + [repr(float(v)) for v in ctrl])
        k += 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(lambda a: subprocess.run(a, capture_output=True, text=True, check=True).stdout, jobs))
    tot = np.sum([[int(v) for v in o.split()] for o in outs], axis=0)
    return dict(reps=int(tot[0]), marks=int(tot[1]), extinct=int(tot[2]), alive=int(tot[3]),
                capped=int(tot[4]), events=int(tot[5]))
