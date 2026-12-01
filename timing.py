"""Finite-time conditional CDF versus the proved limit [tanh tau]^(2^(1-n)).

The error peaks inside an initial layer whose width shrinks with mu, so the scaled-time
grid must reach far below the layer. A grid starting at tau=0.03 (used originally) misses
the peak for small mu and reports the error at its left edge instead. This module uses
tau in [1e-8, 4], records where the maximum occurs, and also keeps the old [0.03, 4]
value for comparison.

Run standalone (`python timing.py`) to regenerate results/timing.csv, results/timing.png
and the `timing` entry of results/summary.json without re-running the Monte Carlo.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import escape, eventual

R = Path(__file__).parent / 'results'
TAU = np.geomspace(1e-8, 4, 600)
OLD_MIN = 0.03


def conditional_cdf(n, mu, ps, tau):
    return escape(n, mu, ps, tau / np.sqrt(mu * ps))[0] / eventual(n, mu, ps)[0]


def timing_analysis(ps=.5, save=True):
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    for n in [2, 3, 4]:
        target = np.tanh(TAU) ** (2 ** (1 - n))
        line, = axs[0].semilogx(TAU, target, '--', label=f'n={n} limit')
        for mu in [1e-3, 1e-7, 1e-11]:
            err = np.abs(conditional_cdf(n, mu, ps, TAU) - target)
            k = int(np.argmax(err)); old = TAU >= OLD_MIN
            if k == 0 or k == len(TAU) - 1:
                raise RuntimeError('maximum at grid edge: extend the scaled-time grid')
            rows.append(dict(n=n, mu=mu, max_abs_error=float(err[k]), argmax_scaled_time=float(TAU[k]),
                             max_abs_error_tau_ge_0p03=float(err[old].max()),
                             scaled_time_min=float(TAU[0]), scaled_time_max=float(TAU[-1])))
            if mu == 1e-3:
                axs[0].semilogx(TAU, conditional_cdf(n, mu, ps, TAU), color=line.get_color(), label=f'n={n}, mu=1e-3')
        v = [r for r in rows if r['n'] == n]
        axs[1].loglog([r['mu'] for r in v], [r['max_abs_error'] for r in v], 'o-', label=f'n={n}, all tau')
        axs[1].loglog([r['mu'] for r in v], [r['max_abs_error_tau_ge_0p03'] for r in v], 'x:', color=axs[1].lines[-1].get_color(),
                      alpha=.6, label=f'n={n}, tau>=0.03 only')
    axs[0].set(xlabel='Scaled time tau', ylabel='Conditional CDF', title='Finite-time CDF vs limit (mu=0.001)')
    axs[0].legend(fontsize=7)
    axs[1].set(xlabel='Synthetic marking parameter mu', ylabel='Maximum absolute error',
               title='Grid maximum error over tau in [1e-8, 4]')
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(R / 'timing.png', dpi=170)
        with (R / 'timing.csv').open('w') as f:
            f.write(','.join(rows[0]) + '\n')
            for r in rows:
                f.write(','.join(str(r[k]) for k in rows[0]) + '\n')
        sp = R / 'summary.json'
        if sp.exists():
            s = json.loads(sp.read_text()); s['timing'] = rows; sp.write_text(json.dumps(s, indent=2))
    plt.close(fig)
    return rows


if __name__ == '__main__':
    for r in timing_analysis():
        print(r, flush=True)
