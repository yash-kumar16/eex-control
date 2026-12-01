# Independent verification of eex-control

Scripts written from scratch to check the project's computations. None of them import
the project's code, except the two `rerun_project_*.py` scripts, whose job is to re-run
the shipped code itself.

| Script | What it checks |
|---|---|
| `indep.py` | Own model code: batched fixed-step RK4 for the controlled backward ODE, forward/adjoint pass for the switching weight w(s), exact stationary recursion, exact one-type Riccati solution, random feasible controls |
| `check1_values.py` | Solver validated against exact one-type solutions (1e-17); the four distinct policy probabilities (float64 and extended precision); mesh spread; budgets; 54.34%; z-scores |
| `check2_optimality.py` | Theorem: w(s) strictly increasing and w' = lambda.(c1 + a x^2); adjoint gradient vs finite differences; SLSQP from random starts on meshes where the switch is not a mesh node (7, 13) and where it is (40); 4,000 random controls; 40-set random-parameter stress test |
| `diag_e.py` | The two stress-test cases where SLSQP stopped early: shows they are flat objectives (gradients down to 1e-50), not counterexamples |
| `mc_thinning.c` | Independent exact simulator in C (Lewis-Shedler thinning, xoshiro256** RNG): a different algorithm and RNG from the project's `control_sim.py` |
| `mc_driver.py`, `mc_lib.py` | 2 validation cases with known answers, then 14M paths over the four distinct control schedules |
| `mc_dfs.c` | Third simulator: particle-by-particle depth-first genealogy, no global event clock, splitmix64 RNG. Used to settle the n=3, T=100 case |
| `investigate_T100.py` | Fresh-seed replication of n=3, T=100 plus neighbouring cases (n=3 T=40, n=2 T=100) |
| `check7_scope.py` | Scope of the proof: front-loading stays optimal for division rates beta = 0.5, 1.5, 3 (the proof never uses b) |
| `check5_baseline.py` | n=2 10% time, n=5 median, Bessel check, one-type check, every analytic value and z-score in `monte_carlo.csv`, replication |
| `check6_timing.py` | Conditional-CDF discrepancy table, recomputed with the singular-perturbation scaling of ASYMPTOTICS.md and BDF; also reports where the maximum sits and the error for tau < 0.03 |
| `rerun_project_sim.py` | Runs the project's own `control_sim.py` / `simulate.py` without numba (stub `njit`). NumPy's legacy RandomState reproduces numba's MT19937 stream, so published counts regenerate exactly |
| `rerun_project_deterministic.py` | Re-runs the project's deterministic pipeline (model.py, control.py) and compares with shipped results |

Original outputs in `*_output.txt` / `rerun_*.txt` are historical and may describe the previous archive, including the former duplicate early/optimised schedule and restricted timing grid. The scripts were adapted to the corrected format. Fresh checks are in `current_check1.txt` and `current_check6.txt`. Multimillion-path historical C runs were not rerun for this release.

Run (from this folder; the project folder path is an argument):

```sh
gcc -O2 -o mc_thinning mc_thinning.c -lm
python3 check1_values.py   ../results/control_summary.json
python3 check2_optimality.py ../results/control_summary.json
python3 mc_driver.py       ../results/control_summary.json
python3 check5_baseline.py ../results
python3 check6_timing.py   ../results/summary.json
python3 rerun_project_sim.py .. control early
```
