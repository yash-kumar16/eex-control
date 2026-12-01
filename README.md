# Optimal control and rare events in multitype branching processes

**Research project — analytical and computational investigation; not a publication or a biologically calibrated model.**

## Question and motivation

Brunet Guasch, Krapivsky and Antal (2024) study a critical multitype birth–death process with consecutive transitions. Their population eventually becomes extinct almost surely, but survival can decay very slowly. Herr et al. (2011) report yeast suppressor variants that escape replication error-induced extinction. Inspired by these papers, this project tests how a hypothetical additional, independently marked branch changes the mathematical process, and asks whether an asymptotic description is useful at finite times.

The starting extension and conditional-time conjecture are set out in the project proposal, *Escape from Error-Induced Extinction* (1 December 2026). This implementation checks the proposed calculations. It does not establish priority or a new biological result. The extension now includes a proved fixed-n conditional-time limit and a globally optimal open-loop control for the stated abstract model.

## Results

| Check | Result |
|---|---:|
| Two-type numerical survival vs exact Bessel solution, maximum absolute error | 8.54e-12 |
| One-type finite-time CDF vs exact Riccati solution, maximum absolute error | 2.16e-13 |
| Baseline two-type time to 10% survival | 104.1283 |
| Baseline five-type median survival time | 65,674.1256 |
| Initial stochastic validation | 150,000 simulated paths, 10 cases |
| Independent repeat of the largest discrepancy | 100,000 paths |
| Event-cap censoring | 0 in these runs |
| Automated tests | 11 passed (6 model, 5 control) |

Time is dimensionless (unit event rates), not directly measured yeast generations. The survival check uses 401 time points from zero to 1e6. The one-type comparison uses the same grid. These checks demonstrate numerical consistency, not experimental validation.

The original 15,000-path run for one synthetic parameter case differed from its analytical prediction by -3.04 binomial standard errors. This is retained in `results/monte_carlo.csv`. A separately seeded 100,000-path repeat gave 38.33% compared with the ODE prediction of 38.2323% (z = 0.636); `results/replication.json` records the repeat. Across the other nine initial cases, deviations were within 1.73 standard errors. An outlier is not by itself proof of a software error or its absence.

![Baseline reproduction](results/baseline.png)

The dashed curves show the published leading-order asymptotic exponent; the solid curves are the independently computed backward equations. They are not digitised data from the paper.

### Main investigation: finite-time asymptotics

The supplied proposal conjectures a conditional distribution with a nested square-root form in the small-marking limit, now proved for fixed n (below). Numerically the convergence is very slow. The error peaks in an initial layer that narrows as the marking parameter shrinks, so the comparison grid runs from scaled time 1e-8 to 4. Largest absolute CDF discrepancy:

| Types | mu = 1e-3 | mu = 1e-7 | mu = 1e-11 |
|---|---:|---:|---:|
| 2 | 0.292 | 0.147 | 0.069 |
| 3 | 0.531 | 0.331 | 0.198 |
| 4 | 0.714 | 0.538 | 0.395 |

An earlier version of this analysis started the grid at scaled time 0.03, missed the peak for small mu, and reported much smaller values (for example 0.019 for four types at mu = 1e-11). The corrected values show that a proved limit can still be a poor finite-parameter approximation, even at mu = 1e-11.

![Timing comparison](results/timing.png)

The fixed-n limit is proved by scalar comparison and a singular perturbation argument in [ASYMPTOTICS.md](ASYMPTOTICS.md). These are synthetic parameters only; the results do not identify actual mutation rates, establish intervention strategies or predict survival of organisms in an experiment. An important distinction is that the event is the birth of a branch marked as ultimately successful, not its later observable establishment.

See [Mathematical note](THEORY.md) for model assumptions, derivation, checks and limitations. Raw results and the seeded simulations are included rather than just selected figures.


## Continuous-time optimisation: completed extension

The state is the vector of finite-horizon marked-event probabilities, and the control is a bounded additional removal clock shared across ordinary particle types. The objective is the terminal backward probability under a fixed integrated effort. See [CONTROL_THEORY.md](CONTROL_THEORY.md) for first-step analysis, the adjoint and a global optimality proof. The switching weight is strictly increasing in remaining time, so a rearrangement argument proves optimality of the calendar-front-loaded bang-bang control for this abstract model. This is not a therapeutic recommendation.

| Control | Backward ODE probability | Monte Carlo estimate | z-score | Trials |
|---|---:|---:|---:|---:|
| none | 0.34560176 | 0.34566 | 0.039 | 100,000 |
| constant | 0.14745171 | 0.14615 | -1.161 | 100,000 |
| early (= optimised) | 0.06733095 | 0.06581 | -1.919 | 100,000 |
| late | 0.29454948 | 0.29447 | -0.055 | 100,000 |

The optimised 16-segment schedule is identical to the analytic early schedule, so it is simulated once. 400,000 paths, no event-cap hits. An earlier version ran a second, separately seeded simulation of the same schedule (0.06628, z = -1.326); pooled with the run above it was 2.3 standard errors low, which an independent 8-million-path check (0.06748 +/- 0.00009) attributes to chance.

The optimiser is never started at the analytic answer. On 4, 8, 16 and 32 segments the switch time is a mesh node and all five starts reach the analytic optimum (objectives agree with it to within 6e-14). On 7 and 13 segments the switch falls inside a segment; the optimiser recovers the predicted front fill with one fractional segment (to 1e-15), whose objective is 7.2e-4 and 2.0e-4 above the continuous optimum. The optimised probability is 54.34% lower relative to the equal-budget constant control (synthetic example). The proof never uses the sign of the net growth rate, so front-loading is also optimal for sub- and supercritical division rates.

![Control comparison](results/control_comparison.png)

![Control schedules](results/control_schedules.png)

**Limitations:** The model assumes a type-independent removal rate, independently assigned marks and perfect knowledge of the parameters. Neither novelty across the literature nor quantitative biological relevance is established. The global theorem concerns only the specified open-loop model. The conditional-time proof is for fixed n and fixed positive success probability; no convergence rate is claimed.

## Reproduce

Python 3.10+ (with compatible NumPy, SciPy and Numba versions).

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run.py
python reproduce_replication.py
python run_control.py
```

`model.py` contains the ODEs and exact formulas; `simulate.py` implements event-by-event simulation; `run.py` generates all initial outputs; `timing.py` regenerates only the finite-time comparison; `reproduce_replication.py` performs the independent repeat; `control.py`, `control_sim.py` and `run_control.py` implement and run the control extension; `tests/` contains deterministic numerical tests. Exact version information from the run is in `results/environment.txt`.

## References

1. M. Brunet Guasch, P. L. Krapivsky and T. Antal (2024), [Error-induced extinction in a multi-type critical birth–death process](https://doi.org/10.1007/s00285-024-02134-4), *Journal of Mathematical Biology* 89, 36.
2. A. J. Herr et al. (2011), [Mutator suppression and escape from replication error-induced extinction in yeast](https://doi.org/10.1371/journal.pgen.1002282), *PLoS Genetics* 7, e1002282.

Related evolutionary-rescue and stochastic-tunnelling literature should be reviewed before claiming originality, including [Schweinsberg (2008), The waiting time for m mutations](https://arxiv.org/abs/0802.3485).

## Independent numerical verification

The accompanying `verification/` directory contains the independently supplied audit scripts and historical logs. The policy-summary and timing scripts were updated for the corrected output schema. Fresh RK4 and BDF cross-checks are recorded in `verification/current_check1.txt` and `verification/current_check6.txt`; the largest timing-grid discrepancy between solvers is below 1.1e-10. Historical large Monte Carlo runs were not rerun for this release. Some historical logs refer to the earlier version; see `verification/README_VERIFICATION.md`. The analysis uses synthetic parameters, and the resource budget is the integral of per-particle removal intensity, not realised removals or an empirical cost.
