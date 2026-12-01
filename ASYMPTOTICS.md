# Rare-mark conditional-time limit: proof

The proposed finite-time conjecture in `THEORY.md` can be proved for the fixed-n model. This proof is for the idealised independently marked process; it does not claim a new result in the branching-process literature.

Fix $n$ and $p_s\in(0,1]$. Put $q=\mu p_s$, $b=\mu(1+p_s)$, $a=1-\mu$ and $\alpha_i=2^{-(n-i+1)}$. For each type write

$$F_i(t)=q^{\alpha_i}y_i(\tau),\qquad \tau=t\sqrt q.$$

The stationary quadratic recursion implies $F_i(\infty)/q^{\alpha_i}\to1$ as $q\to0$: for $i=n$, $aF_n^2+bF_n=q$; for earlier types the right side is $q+F_{i+1}\sim q^{2\alpha_i}$, and the linear term is lower order. This follows directly by the rationalised root formula. The finite-time functions are nonnegative, monotone in $\tau$ (CDFs), and bounded by the scaled stationary values, uniformly bounded as $q\to0$ for fixed n.

For the last type,

$$y_n'=1-bq^{-1/2}y_n-a y_n^2,\qquad y_n(0)=0.$$

Continuous dependence (or the exact Riccati formula) gives $y_n\to\tanh\tau$ uniformly on compact intervals. For $i<n$,

$$\varepsilon_i y_i'=y_{i+1}+q^{1-2\alpha_i}-bq^{-\alpha_i}y_i-a y_i^2,\qquad \varepsilon_i=q^{1/2-\alpha_i}\to0.$$

Assume inductively $y_{i+1}\to g(\tau)$ uniformly on compact intervals with $g$ continuous, nondecreasing, and positive at positive times. Fix $\tau>0$ and $0<h<\tau$. On $[\tau-h,\tau]$, the forcing $y_{i+1}+q^{1-2\alpha_i}$ lies between its endpoint values $L_q,H_q$. The scalar comparison principle bounds $y_i$ between solutions of the constant-forcing Riccati equations with forcing $L_q,H_q$ and initial states zero and a uniform upper bound respectively. Their positive equilibria converge to $\sqrt{g(\tau-h)}$ and $\sqrt{g(\tau)}$. For positive limiting forcing, solutions converge to the positive equilibrium on the fast time scale: factoring the quadratic shows an exponential rate bounded below by a positive constant in fast time (the negative equilibrium stays bounded away from zero). Since $h/\varepsilon_i\to\infty$, this yields

$$\sqrt{g(\tau-h)}\le\liminf y_i(\tau)\le\limsup y_i(\tau)\le\sqrt{g(\tau)}.$$

Let $h\downarrow0$. Continuity gives pointwise convergence to $\sqrt{g(\tau)}$. At zero both sides vanish. Monotonicity of each $y_i$ and continuity of the limit imply uniform convergence on compact intervals: partition the interval into finitely many subintervals on which the limit varies by less than a prescribed tolerance, then bound each monotone function by its endpoint values. This completes the induction.

Consequently,

$$\frac{F_1(\tau/\sqrt{\mu p_s})}{F_1(\infty)}\longrightarrow [\tanh\tau]^{2^{1-n}}.$$

The convergence is also uniform on $[0,\infty)$ for the normalised CDFs: choose a large fixed $M$ with limiting CDF at least $1-\eta$; monotonicity and the common upper bound 1 control the remaining tail. No rate of convergence is claimed. The numerical discrepancies in `results/timing.csv` remain important: a true limiting theorem need not be an accurate approximation at finite parameter values. The result holds for fixed n and fixed positive $p_s$, not for simultaneous limits in these parameters.
