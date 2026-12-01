# Methodology and implementation

**Rare events and criticality in multitype branching processes**  
Technical companion to the research prototype. This document explains the actual code and recorded experiments, including the control extension, not a proposed future implementation.

## 1. Research question and source material

The question is how a rare additional branch changes the survival-related predictions of a critical multitype stochastic process, and whether its limiting-time approximation remains accurate at finite parameter values.

The baseline is the consecutive-transition birth–death process of Brunet Guasch, Krapivsky and Antal (2024), [Error-induced extinction in a multi-type critical birth–death process](https://doi.org/10.1007/s00285-024-02134-4). [Herr et al. (2011)](https://doi.org/10.1371/journal.pgen.1002282) provides the biological motivation for considering an alternative pathway. The supplied project proposal, *Escape from Error-Induced Extinction* (1 December 2026), specifies the independently marked branch extension, stationary recursion and conditional-time conjecture. These are starting hypotheses and calculations, not priority claims. The implementation does not fit experimental data or simulate a biological intervention. All rates are dimensionless synthetic parameters. Paper PDFs and experimental datasets are not included in the archived implementation; the original references are linked.

## 2. Constructing the branching process

Let $Z(t)=(Z_1(t),\ldots,Z_n(t))$ be the counts of ordinary particles, starting from $Z(0)=e_1$. Each particle acts independently. In the baseline, a type-$i$ particle has two independent exponential clocks, each with rate 1. A birth adds one particle of type $i$; a transition removes one particle of type $i$ and adds one of type $i+1$ for $i<n$, or simply removes it for $i=n$. Thus the total ordinary count changes by +1 at birth, stays constant at intermediate transitions, and changes by -1 at final-type removal. Criticality here refers to the diagonal birth-minus-removal rate, not to a constant total expected count across all types.

Let $S_i(t)=\Pr_i(Z(t)\ne0)$. Condition on the first time interval $dt$. With probability $1-2dt+o(dt)$ no event occurs; a birth occurs with probability $dt+o(dt)$, and a transition occurs with the same probability. Two independent ordinary descendants survive with probability $1-(1-S_i)^2$ (at least one survives). Hence

$$S_i(t+dt)=(1-2dt)S_i(t)+dt[2S_i(t)-S_i(t)^2]+dt S_{i+1}(t)+o(dt),$$

which gives

$$S_i'=S_{i+1}-S_i^2,\qquad S_{n+1}=0,\quad S_i(0)=1.$$

The one-type solution is $S_1(t)=(1+t)^{-1}$. For two types the earlier component solves a Riccati equation; substituting $S_1=y'/y$ reduces it to $y''=y/(1+t)$. The resulting modified Bessel expression is derived in `THEORY.md` and evaluated independently by `bessel_survival()` in `model.py`. The leading asymptotic prediction used for comparison is $(1+t)^{-2^{1-n}}$ for an initial type-1 particle.

## 3. Adding the abstract marked branch

A division is modified as follows. With probability $1-\mu$ it produces two ordinary daughters. With probability $\mu$ it produces one ordinary daughter and an independently marked alternative daughter. The latter is labelled ultimately successful with probability $p_s$. If its mark is unsuccessful, it is discarded from the ordinary process. If successful, the simulation records the event and stops. This models the time of birth of an ultimately successful marked branch, **not** the time of observable establishment. The ordinary transition mechanism is unchanged. The simulation has no explicit population of alternative descendants.

Define $F_i(t)$ as the probability of a successful marked birth by time $t$, starting from one type-$i$ particle. Define $h_i=1-F_i$. A division creates no successful mark within the remaining horizon with probability $(1-\mu)h_i^2+\mu(1-p_s)h_i$. The transition contributes $h_{i+1}$, with $h_{n+1}=1$ because a removed particle has no descendants. Conditioning on the first interval gives

$$h_i'=(1-\mu)h_i^2+\mu(1-p_s)h_i+h_{i+1}-2h_i.$$

Substitute $h_i=1-F_i$ and expand:

$$F_i'=F_{i+1}+\mu p_s-\mu(1+p_s)F_i-(1-\mu)F_i^2,$$

$$F_i(0)=0,\qquad F_{n+1}=0.$$

This is the backward equation implemented by `escape()`.

### Infinite-time probability

Since $F_i$ is a CDF, its limit $x_i$ exists. At equilibrium set the derivative to zero and solve backwards from $x_{n+1}=0$. Put $a=1-\mu$, $b=\mu(1+p_s)$ and $d_i=\mu p_s+x_{i+1}$. The quadratic is $a x_i^2+b x_i-d_i=0$. Its nonnegative root is implemented as

$$x_i=\frac{2d_i}{b+\sqrt{b^2+4ad_i}}.$$

This rationalised expression avoids subtracting nearly equal numbers. The code returns zero when $d_i=0$, and the expression also handles $\mu=1$ by reducing to the linear solution. For fixed $p_s>0$ and fixed $n$ as $\mu\to0$, the leading balances are $x_n\sim\sqrt{\mu p_s}$ and $x_i\sim\sqrt{x_{i+1}}$. Induction yields $x_1\sim(\mu p_s)^{2^{-n}}$. These limits are not asserted uniformly over $n$ or $p_s$.

## 4. Numerical implementation of the backward equations

`model.py` uses NumPy arrays ordered from type 1 to type n. `shift(x)` returns $(x_2,\ldots,x_n,0)$, implementing the final-type boundary. `survival()` integrates the baseline system with SciPy's implicit Radau solver. The default relative and absolute tolerances are $10^{-10}$ and $10^{-12}$. `bessel_survival()` uses exponentially scaled modified Bessel functions (`ive`, `kve`) to avoid overflow at large time.

For the marked model the stationary probabilities can be very small, so `escape()` first computes the exact stationary vector $x$ and solves for $z_i=F_i/x_i$ when $x_i>0$. The transformed derivative is the original right-hand side evaluated at $F=x\odot z$, divided componentwise by $x$. This keeps the scale of the unknowns comparable, even when $\mu$ is small. Zero-event cases are returned directly. Radau is again used with the same tolerances; the solution is multiplied by $x$ to recover $F$.

For $n=1$ the independent exact check uses $a=1-\mu$, $b=\mu(1+p_s)$, $c=\mu p_s$, $d=\sqrt{b^2+4ac}$ and $r=2c/(b+d)$:

$$F(t)=r\frac{1-e^{-dt}}{1+[(d-b)/(d+b)]e^{-dt}}.$$

`exact_one()` evaluates the numerator via `-expm1(-d*t)` for accuracy near zero. The present implementation expects nonnegative increasing time grids with a positive final time, valid probability parameters and a positive integer number of types. It is research code rather than a fully validated general-purpose library; it does not explicitly check all invalid inputs or the solver's success flag.

## 5. Event-by-event simulation (Gillespie algorithm)

`simulate.py` independently simulates the continuous-time Markov process. Numba's `njit` compiles the inner loop. There is no discrete time step and no Euler approximation. At each event, the total hazard is $2N$, where $N=\sum_i Z_i$. The time to the next event is exponentially distributed with mean $1/(2N)$, the type is sampled with probability $Z_i/N$, and the event is birth or transition with equal probabilities. These probabilities follow directly from the individual unit-rate clocks.

The actual simulator logic is:

```text
for each independent trajectory:
    start with one ordinary particle of type 1, t = 0
    until extinction, horizon, successful mark, or event cap:
        sample waiting time from Exp(rate = 2*N)
        if next event is after T: record alive/no mark, stop
        select a particle uniformly among the N ordinary particles
        sample birth or transition with equal probability
        if birth:
            sample ordinary versus alternative branch
            if ordinary: add one same-type particle
            if alternative: sample independent success label
                if successful: record time and founder type, stop
                otherwise: ordinary counts stay unchanged
        if transition:
            remove one selected particle
            if not final type: add one particle of next type
            otherwise: decrement N
```

The simulator returns three arrays: status (0 extinct without mark, 1 alive at horizon without mark, 2 marked birth, 3 event cap reached), event time (NaN unless a mark occurred), and founder type (one-based; -1 unless a mark occurred). The default cap is 200,000 events per trajectory. A cap hit is unresolved, not extinction; none occurred in the recorded runs. The provided estimator divides by all trials and would be a lower bound if trajectories were censored, so future runs with censoring require explicit bounds or a revised estimator. The simulation stops at the first successful mark; the founder statistics refer to that first mark only, conditional on a mark by the stated horizon.

## 6. Reproducible experiments actually performed

The experiments are orchestrated by `run.py`.

| Experiment | Implementation | Output |
|---|---|---|
| Baseline reproduction | n=1–5; 401 times including zero and a logarithmic grid from 0.001 to 1,000,000; compare leading asymptotic curves | `results/baseline.png` |
| Exact baseline check | Compare n=2 Radau and independent Bessel formula on that grid | `results/summary.json` |
| Baseline survival thresholds | Brent root finding for n=2 survival=0.1 and n=5 survival=0.5 | `results/summary.json` |
| Monte Carlo validation | 10 cases × 15,000 paths; p_s=0.5; seeds 1729 through 1738; horizon and parameters in CSV | `results/monte_carlo.csv` |
| One-type marked check | Compare Radau and exact Riccati solution at mu=0.001, p_s=0.5 on baseline grid | `results/summary.json` |
| Conditional timing investigation | n=2,3,4; mu=0.001, 10^-7, 10^-11; p_s=0.5; 600 log-spaced scaled times from 10^-8 to 4 (`timing.py`) | `results/timing.csv`, `results/timing.png` |
| Independent larger repeat | n=3, mu=0.001, p_s=0.5, T=100; 100,000 paths, seed 987654 | `results/replication.json` |
| Open-loop control (`run_control.py`) | n=3, mu=0.001, p_s=0.5, T=40, budget 4, bound 0.2; SLSQP on 4, 7, 8, 13, 16, 32 segments from five starts that exclude the analytic answer; 100,000 controlled paths per distinct schedule, seeds 8900-8903 | `results/control_summary.json`, `results/control_comparisons.csv`, `results/control_*.png` |

For each Monte Carlo comparison, the analytical probability $p$ is computed using the backward ODE. With $M$ independent trials and $K$ observed events, the estimate is $\hat p=K/M$, the reference standard error is $\sqrt{p(1-p)/M}$ and the reported z-score is $(\hat p-p)/\mathrm{SE}$. Baseline cases count status 1; extended cases count status 2. The original n=3 discrepancy at T=100 is -3.039 standard errors (37.0267% versus 38.2323%); it is retained, not replaced. The independent larger sample yields 38.33%, z=0.636. The latter is an independent numerical consistency check, not a formal proof of simulator correctness or model validity.

## 7. Why finite-time analysis is the central investigation

The conditional CDF of the marked-birth time, given that one eventually occurs, is $F_1(t)/x_1$. Rescale time by $\tau=t\sqrt{\mu p_s}$. The exact one-type formula yields $\tanh(\tau)$ in the fixed-$p_s$ small-$\mu$ limit, and [ASYMPTOTICS.md](ASYMPTOTICS.md) proves that for fixed n the limiting CDF is $[\tanh(\tau)]^{2^{1-n}}$, uniformly in $\tau$. `timing.py` evaluates the actual conditional CDF on 600 log-spaced points $\tau\in[10^{-8},4]$ and reports the maximum absolute difference from the limit and where it occurs. This is a maximum over a finite grid, not a rigorous supremum; the code raises an error if the maximum lands on the grid edge.

The error peaks inside an initial layer whose width shrinks with $\mu$ (for n=4 the peak sits at $\tau\approx0.095$, $0.009$ and $0.0008$ at $\mu=10^{-3},10^{-7},10^{-11}$). An earlier version used a grid starting at $\tau=0.03$; for small $\mu$ that grid missed the peak and reported the error at its left edge, which understated the error (for example 0.019 instead of 0.39 for n=4, $\mu=10^{-11}$). Corrected values for n=4 are approximately 0.714, 0.538 and 0.395 at $\mu=10^{-3},10^{-7},10^{-11}$ (n=3: 0.531, 0.331, 0.198; n=2: 0.292, 0.147, 0.069). The proved limit therefore holds, but convergence in the uniform norm is very slow: a small limiting parameter does not mean the limit is a good finite-parameter approximation. No convergence rate or error bound has been established. The figures are generated from synthetic model computations, not measured data.

## 8. Tests and reproducibility

`tests/test_model.py` contains six tests: published one- and two-type baseline checks; stationary quadratic residuals and probability bounds; zero-event limits and exact one-type marked solution; finite-time CDF monotonicity and upper bound by the stationary solution; direct log slopes of the stationary recursion near mu=0; and a check that the timing grid resolves the initial layer (the maximum error lies strictly inside the grid). `tests/test_control.py` contains five tests: zero-control reduction, forward sensitivities against central differences, subdivision invariance, budget and baseline consistency, and recovery of the analytic front fill (including one fractional segment) on a 7-segment mesh where the switch time is not a mesh node. The slope check uses exact recursion values, not a regression on Monte Carlo data. The original log is `results/test_log.txt`; a later rerun is provided separately as `results/test_log_recheck.txt`; the current 11-test suite log is `results/extended_test_log.txt`. These tests are deterministic and do not constitute statistical validation on their own; stochastic comparisons are recorded separately.

Run from the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run.py
python reproduce_replication.py
python run_control.py
python timing.py   # regenerates only the timing outputs, no Monte Carlo
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. See `results/environment.txt` for versions used in the original run. `requirements.txt` specifies minimum versions rather than locking them, so exact bitwise reproduction across platforms and dependency versions is not guaranteed. The rerun scripts overwrite their generated output files; keep the supplied originals if comparing versions. No external dataset is needed.

## 9. Scope and remaining limitations

- The model assumes independent branches and a fixed success label, with no ancestry-dependent fitness, competition or spatial structure. It is not biologically calibrated.
- The extension tests a hypothetical marked event, not actual clinical treatment, genetic protocols, or measured establishment times.
- The initial proposal's full founder-type asymptotics and mean-count Monte Carlo validation were not implemented as separate completed investigations. Only the last-type share at finite horizons is recorded; there is no full founder histogram or saved path-level data. The intervention extension is implemented as the abstract open-loop control problem in `CONTROL_THEORY.md` and `run_control.py`.
- The conditional-time limit is proved for fixed n and fixed positive $p_s$ ([ASYMPTOTICS.md](ASYMPTOTICS.md)), with no convergence rate; the numerics show the convergence is very slow. Nothing here establishes novelty or accuracy for real systems.
- The archive preserves the complete existing source code and recorded outputs. This methodology is added retrospectively to explain what the code actually does.

## 10. File map

- `README.md`: research question, headline findings and reproduction instructions.
- `THEORY.md`: original mathematical note, including the explicit Bessel expression and derivations.
- `ASYMPTOTICS.md`: proof of the fixed-n conditional-time limit.
- `CONTROL_THEORY.md`: controlled backward equations, adjoint and global optimality proof.
- `METHODOLOGY.md`: this detailed implementation and experiment guide.
- `model.py`: analytical solutions and numerical backward equations.
- `simulate.py`: stochastic simulation of the uncontrolled process.
- `control.py`: controlled backward ODE with forward sensitivities, analytic front fill, SLSQP optimiser.
- `control_sim.py`: exact simulation with piecewise-constant removal rates.
- `timing.py`: finite-time conditional CDF versus the proved limit.
- `run.py`: main experiment runner; `run_control.py`: control experiments.
- `reproduce_replication.py`: independently seeded repeat.
- `tests/test_model.py` (six tests) and `tests/test_control.py` (five tests).
- `requirements.txt`, `.gitignore`: dependencies and repository hygiene.
- `results/`: saved summary data, figures, Monte Carlo comparisons, control results, environment information and test logs, plus the preserved original run console log.

Related research: [Schweinsberg (2008), The waiting time for m mutations](https://arxiv.org/abs/0802.3485). Review related branching-process and evolutionary-rescue literature before claiming novelty.


## Extension: continuous-time control and the conditional-time limit

See [CONTROL_THEORY.md](CONTROL_THEORY.md) for the controlled backward system, adjoint proof, numerical sensitivities and event simulation, and [ASYMPTOTICS.md](ASYMPTOTICS.md) for the proof of the conditional-time limit. Run `python run_control.py` to reproduce the control experiments. The new calculations are for synthetic dimensionless models only.
