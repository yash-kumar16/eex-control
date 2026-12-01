# Continuous-time optimal control of a marked multitype branching process

## 1. Research question

Can the timing of a bounded change to an abstract branching process alter the probability of a rare marked event by a fixed horizon, even when the total amount of change is identical? The baseline is Brunet Guasch, Krapivsky and Antal (2024), DOI [10.1007/s00285-024-02134-4](https://doi.org/10.1007/s00285-024-02134-4). The marked-branch construction is described in `THEORY.md`. All variables here are dimensionless; this is a conceptual mathematical model, not a treatment protocol, a biological intervention or a calibrated prediction.

## 2. Controlled backward equations

Add a time-dependent removal clock of rate $v(t)$ to each ordinary particle, independent of its other clocks. Let $x_i(s)$ be the probability of at least one successful mark before calendar time $T$ from a single type-$i$ particle introduced at time $T-s$. Set $u(s)=v(T-s)$ (remaining-time convention). Conditioning on the next infinitesimal interval gives

$$\dot x_i=x_{i+1}+c-(b+u)x_i-a x_i^2,\qquad x_i(0)=0,\quad x_{n+1}=0,$$

where $a=1-\mu$, $b=\mu(1+p_s)$ and $c=\mu p_s$. The extra removal leads to a no-mark outcome, hence contributes $-ux_i$, not a change to the successful mark probability. Reversal of the control is essential: time zero for the backward ODE is the terminal calendar time. The state is the vector of probabilities, not expected particle counts. The terminal objective $J(u)=x_1(T)$ is the actual event probability of the stochastic model.

The admissible controls are measurable $0\le u\le U$ almost everywhere with $\int_0^T u\,ds=B$, $0<B<UT$. Minimise $J$. This is an open-loop, finite-horizon control problem with a fixed total effort and pointwise bounds. Uniform removal across types and independent marks are strong simplifying assumptions.

## 3. Global optimality theorem (not merely a numerical optimum)

**Proposition.** For fixed $n,T$, $0<\mu\le1$, $0<p_s\le1$, $0<B<UT$, a global minimiser is $u_*(s)=U$ for $s\in[T-B/U,T]$ and zero otherwise. In calendar time this is a front-loaded bang-bang control. It is unique up to equality almost everywhere under these assumptions. This is a theorem for this specific mathematical model only.

**Proof.** Write $f(x)=Mx+c\mathbf1-bx-a x^{\odot2}$ where $Mx=(x_2,\ldots,x_n,0)^\top$. The vector field $f(x)-ux$ preserves the probability cube: the lower boundary derivative is nonnegative, and at $x_i=1$ the derivative is at most zero. The solution is bounded and unique for each bounded measurable control. For a control variation $h$, the first variation $z$ solves

$$z'=(Df(x)-uI)z-hx,\qquad z(0)=0.$$

Introduce the adjoint $\lambda$ with $\lambda(T)=e_1$ and $\lambda'=-(Df(x)-uI)^\top\lambda$. The state Jacobian is Metzler (off-diagonal entries nonnegative), so the positive state-transition matrix implies $\lambda(s)\ge0$ and $\lambda_1(s)>0$ for $0\le s\le T$ (the diagonal transition is strictly positive). Integrating the derivative of $\lambda^\top z$ gives

$$DJ(u)[h]=-\int_0^T w(s)h(s)\,ds,\quad w(s)=\lambda(s)^\top x(s).$$

The switching weight is strictly increasing, since almost everywhere

$$w'=\lambda^\top[f(x)-Df(x)x]=\lambda^\top(c\mathbf1+a x^{\odot2})>0.$$

Importantly the $u$ terms and the linear coupling cancel, regardless of the chosen admissible control. Let $s_*=T-B/U$. For any feasible $u$, set $h=u_*-u$. Its integral is zero, $h\le0$ before $s_*$ and $h\ge0$ afterwards. Thus $\int wh=\int(w-w(s_*))h\ge0$, with strict inequality if $h$ differs from zero on a set of positive measure. To establish global rather than local optimality, interpolate $u_\theta=(1-\theta)u+\theta u_*$; all controls on this segment are feasible. The same monotonicity holds at every $u_\theta$, so $dJ(u_\theta)/d\theta=DJ(u_\theta)[h]\le0$, strictly for a nontrivial difference. Integrate from 0 to 1. This proves the claim. The differentiability argument follows from the bounded state, polynomial vector field and standard variational ODE estimates (or directly from Gronwall applied to the difference quotient). $\square$

The proof never uses the value of $b$: the identity for $w'$, the sign of $\lambda$ and the invariance of the cube hold for any division rate $\beta>0$ (with $a=\beta(1-\mu)$, $b=1-\beta+\beta\mu(1+p_s)$, $c=\beta\mu p_s$), so front-loading is optimal for sub- and supercritical variants too. The theorem does not require a discretisation. It also shows why numerical optimisation is unnecessary once the model's structure is understood. If $c=0$ the objective is identically zero and uniqueness fails. The argument does not transfer automatically to type-specific controls, control-dependent marking, feedback, or other objectives; these are distinct mathematical problems.

## 4. Numerical independent checks

`control.py`: reverse calendar segments; integrate the ODE with DOP853 and augment it with forward sensitivities to each piecewise-constant control. With $S_j=\partial x/\partial v_j$,

$$S_j'=(Df(x)-uI)S_j-\mathbf1_{\text{segment }j}x.$$

Use the terminal sensitivity as the objective gradient for SLSQP. The five starts are uniform, back-loaded, a centred block and two random convex combinations of these; the analytic answer is deliberately not a start. Six grids (4, 7, 8, 13, 16, 32 segments) use the same budget and bounds. On 4, 8, 16 and 32 segments the switch time $B/U=20$ is a mesh node, so the discrete optimum equals the continuous one exactly. On 7 and 13 segments the switch falls inside a segment; the same rearrangement argument applied to segment integrals of $w$ shows the discrete optimum is the front fill with one fractional segment (for 7 segments, $[U,U,U,U/2,0,0,0]$), slightly above the continuous optimum. The optimiser is compared with this prediction and with the continuous optimum; results are re-evaluated with tighter integration tolerances. Numerical multistart agreement alone would not establish a global optimum; the proposition does. In flat regimes (heavy early removal makes later gradients as small as $10^{-30}$) a generic optimiser can stop short of the optimum, which is a further reason to rely on the theorem.

`control_sim.py`: exact event simulation within each piecewise-constant calendar segment, with total clock rate $(2+v)N$. When an exponential draw crosses a segment boundary, move to the boundary without a jump and resample under the new rate. Choose type proportional to count and event proportional to rate. A successful mark stops the path. Reaching the cap is flagged rather than treated as failure. Independent RNG seeds are used for each policy. The optimised 16-segment schedule coincides with the early schedule, so it is simulated once (reported as `early (= optimised)`); a separate run is made only if the two differ.

`run_control.py`: produces raw CSV, JSON, figures and a log. `tests/test_control.py` checks the zero-control reduction, analytical sensitivities against central differences, subdivision invariance, budget/baseline consistency, and recovery of the fractional front fill on a 7-segment mesh. The baseline tests remain intact.
