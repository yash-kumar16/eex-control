# Mathematical note

## 1. Baseline reproduction

Let S_i(t) be the probability that at least one particle is alive at time t starting from one particle of type i. Independently, a particle splits into two of its own type at rate 1 and moves to the next type at rate 1 (or disappears for the final type). Conditioning on the first infinitesimal interval gives the published backward system:

$$S_i'=S_{i+1}-S_i^2,\quad S_{n+1}=0,\quad S_i(0)=1.$$

For one type, $S_n(t)=1/(1+t)$. For two types, $S_1'=1/(1+t)-S_1^2$. Set $S_1=y'/y$ to obtain $y''=y/(1+t)$. Writing $q=1+t$ and $z=2\sqrt q$, the general solution is $y=\sqrt q[A I_1(z)+B K_1(z)]$. The initial condition gives

$$B/A=\frac{I_0(2)-I_1(2)}{K_0(2)+K_1(2)}.$$

Using Bessel derivative identities,

$$S_1(t)=\frac{A I_0(z)-B K_0(z)}{\sqrt q[A I_1(z)+B K_1(z)]}.$$

The implementation evaluates scaled Bessel functions to avoid overflow. The baseline reproduction uses the leading asymptotic exponent from the 2024 paper rather than claiming a new derivation of that result.

## 2. Independently marked branch model (from supplied proposal)

At a division an alternative outcome occurs with probability $\mu$: one ordinary daughter remains and the other branch is independently labelled ultimately successful with probability $p_s$. Unsuccessful marked branches are irrelevant to the event and are discarded. With probability $1-\mu$ the ordinary particle produces two ordinary daughters. The transition rate remains one. This is an abstract branching process: the success label is assigned at birth and does not describe elapsed time to establishment.

Write $F_i(t)$ for the probability of a successful mark by time t, starting from one particle of type i. The no-event probability $h_i=1-F_i$ obeys

$$h_i'=(1-\mu)h_i^2+\mu(1-p_s)h_i+h_{i+1}-2h_i,$$

with $h_i(0)=1$ and $h_{n+1}=1$ (the removed particle cannot produce any subsequent event). Consequently

$$F_i'=F_{i+1}+\mu p_s-\mu(1+p_s)F_i-(1-\mu)F_i^2,$$

where $F_i(0)=0$ and $F_{n+1}=0$. The infinite-time probability $x_i$ solves the corresponding triangular quadratic. The implementation uses a rationalised root, avoiding subtraction of nearly equal terms. The no-success limits are handled separately.

For one type define $a=1-\mu$, $b=\mu(1+p_s)$, $c=\mu p_s$, $d=\sqrt{b^2+4ac}$ and $r=2c/(b+d)$. For $c>0$,

$$F(t)=r\frac{1-e^{-dt}}{1+\frac{d-b}{d+b}e^{-dt}}.$$

This supplies a separate check on the finite-time solver.

For fixed positive $p_s$ and fixed n as $\mu\to0$, the stationary recursion has leading balance $x_n^2\sim\mu p_s$ and $x_i^2\sim x_{i+1}$. Induction yields the exponent $2^{-n}$ for the first type, as proposed in the supplied note. Direct finite-difference log slopes of the recursion are tested against this exponent. The result is not uniform in n or in $p_s\to0$.

## 3. Finite-time conjecture

Let $\tau=t\sqrt{\mu p_s}$. The one-type exact solution implies a limiting conditional CDF $\tanh\tau$. The supplied proposal suggests that earlier types follow a quasi-steady balance and thus have conditional CDF $[\tanh\tau]^{2^{1-n}}$ in the small-$\mu$ limit. The comparison proof in [ASYMPTOTICS.md](ASYMPTOTICS.md) establishes this limit for fixed n and fixed positive marking-success probability, including the neighbourhood of zero.

We integrate the dimensionless equations with equilibrium-normalised variables and compare the conditional CDF against the limit on a logarithmic grid in $\tau\in[10^{-8},4]$ (`timing.py`). The grid must reach well below the initial layer, where the error peaks; that layer narrows as $\mu$ decreases. `results/timing.csv` gives the maximum absolute discrepancy on the grid and where it occurs. The discrepancy decreases with $\mu$ but slowly (about 0.71, 0.54 and 0.39 for n=4 at $\mu=10^{-3},10^{-7},10^{-11}$), consistent with the proved limit and with no useful convergence rate in this range.

## 4. Validation and interpretation

The Gillespie simulator samples the waiting time from the exponential law with rate twice the ordinary population size, then chooses an ordinary particle and a birth or transition event with equal probabilities. Labels are sampled independently. Event-cap hits are explicitly counted; there were none in the reported comparisons. Survival of the baseline uses the indicator of a nonempty population at the horizon; the extension uses the indicator of a successful mark before the horizon. They are different events. The simulation comparisons use binomial standard errors computed at the analytical probability. A larger, independently seeded replication of one outlier is retained in addition to the original sample.

This project checks formulas and algorithms, not the biological accuracy of an antimutator model. No experimental data are fitted. The model ignores fitness heterogeneity, competition, inherited damage and spatial structure; the success label is assumed independent of the ordinary process. Further literature review is needed before making novelty claims. The conditional-time limit is proved in ASYMPTOTICS.md; a dimensionless abstract control extension and global optimality proof are in CONTROL_THEORY.md. No biological intervention is modelled.
