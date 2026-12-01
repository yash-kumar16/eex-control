"""Independent re-implementation of the controlled marked branching model.

Nothing here imports the project's code. Solvers are hand-written fixed-step
RK4 (batched over many controls at once), so they share no integrator with the
project (which uses SciPy DOP853 / Radau).

State convention (same maths as CONTROL_THEORY.md, derived again by hand):
  x_i(s) = P(successful mark before calendar time T | one type-i particle at T-s)
  dx_i/ds = x_{i+1} + c - (b+u(s)) x_i - a x_i^2,  x(0)=0,  x_{n+1}=0
  a = 1-mu, b = mu(1+ps), c = mu ps,  u(s) = v(T-s)
"""
import numpy as np


def coeffs(mu, ps, dtype=np.float64):
    return dtype(1.0) - dtype(mu), dtype(mu) * (dtype(1.0) + dtype(ps)), dtype(mu) * dtype(ps)


def _rhs(x, bu, a, c):
    # x: (B, n); bu: (B, 1) = b + u
    r = c - bu * x - a * x * x
    r[:, :-1] += x[:, 1:]
    return r


def solve_J(controls, n, mu, ps, T, h_target=0.01, dtype=np.float64, full=False):
    """Terminal probability x_1(T) for a batch of piecewise-constant controls.

    controls: (B, m) array, calendar order, uniform mesh on [0, T].
    Returns (B,) array of J = x_1(T)  (and the full terminal state if full=True).
    """
    U = np.atleast_2d(np.asarray(controls, dtype=dtype))
    Bt, m = U.shape
    a, b, c = coeffs(mu, ps, dtype)
    dt = dtype(T) / m
    k = max(1, int(np.ceil(float(dt) / h_target)))
    h = dt / k
    x = np.zeros((Bt, n), dtype=dtype)
    for j in range(m - 1, -1, -1):          # remaining time walks calendar segments backwards
        bu = (b + U[:, j])[:, None]
        for _ in range(k):
            k1 = _rhs(x, bu, a, c)
            k2 = _rhs(x + (h / 2) * k1, bu, a, c)
            k3 = _rhs(x + (h / 2) * k2, bu, a, c)
            k4 = _rhs(x + h * k3, bu, a, c)
            x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return (x[:, 0], x) if full else x[:, 0]


def solve_J_abc(controls, n, a, b, c, T, h_target=0.01):
    """Same as solve_J but with the ODE coefficients a, b, c given directly
    (used to test the proof's scope, e.g. a division rate beta != 1)."""
    U = np.atleast_2d(np.asarray(controls, float)); Bt, m = U.shape
    dt = T / m; k = max(1, int(np.ceil(dt / h_target))); h = dt / k
    x = np.zeros((Bt, n))
    for j in range(m - 1, -1, -1):
        bu = (b + U[:, j])[:, None]
        for _ in range(k):
            k1 = _rhs(x, bu, a, c); k2 = _rhs(x + h / 2 * k1, bu, a, c)
            k3 = _rhs(x + h / 2 * k2, bu, a, c); k4 = _rhs(x + h * k3, bu, a, c)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x[:, 0]


def forward_backward(controls, n, mu, ps, T, h_target=0.01):
    """State x(s), adjoint lambda(s) and switching weight w(s)=lambda.x on a grid.

    Forward pass stores x on a grid of step h; the adjoint is integrated backwards
    with RK4 of step 2h using the stored midpoint states (exact stage values).
    Returns s (G,), x (B,G,n), lam (B,G,n), w (B,G), wdot_formula (B,G) on the 2h grid.
    """
    U = np.atleast_2d(np.asarray(controls, dtype=float))
    Bt, m = U.shape
    a, b, c = coeffs(mu, ps)
    dt = T / m
    k = max(4, int(np.ceil(dt / h_target)))
    k += (-k) % 4                            # multiple of 4: even coarse steps per segment (Simpson)
    h = dt / k
    # control as a function of remaining-time fine step index
    useg = U[:, ::-1]                         # remaining-time order
    nsteps = m * k
    xs = np.zeros((Bt, nsteps + 1, n))
    x = np.zeros((Bt, n))
    for i in range(nsteps):
        bu = (b + useg[:, i // k])[:, None]
        k1 = _rhs(x, bu, a, c); k2 = _rhs(x + h / 2 * k1, bu, a, c)
        k3 = _rhs(x + h / 2 * k2, bu, a, c); k4 = _rhs(x + h * k3, bu, a, c)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs[:, i + 1] = x
    # adjoint in sigma = T - s:  d lam_i/d sigma = lam_{i-1} - (b + u + 2 a x_i) lam_i
    def adj(lam, xx, bu):
        r = -(bu + 2 * a * xx) * lam
        r[:, 1:] += lam[:, :-1]
        return r
    H = 2 * h
    G = nsteps // 2
    lam = np.zeros((Bt, n)); lam[:, 0] = 1.0
    lams = np.zeros((Bt, G + 1, n)); lams[:, G] = lam
    for g in range(G, 0, -1):                # coarse index g <-> s = g*H ; step to g-1
        i_hi, i_mid, i_lo = 2 * g, 2 * g - 1, 2 * g - 2
        bu = (b + useg[:, i_lo // k])[:, None]   # both fine steps lie in the same segment (k even)
        k1 = adj(lam, xs[:, i_hi], bu)
        k2 = adj(lam + H / 2 * k1, xs[:, i_mid], bu)
        k3 = adj(lam + H / 2 * k2, xs[:, i_mid], bu)
        k4 = adj(lam + H * k3, xs[:, i_lo], bu)
        lam = lam + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        lams[:, g - 1] = lam
    xg = xs[:, ::2]
    w = np.einsum('bgi,bgi->bg', lams, xg)
    wdot = np.einsum('bgi,bgi->bg', lams, c + a * xg * xg)
    s = np.arange(G + 1) * H
    return s, xg, lams, w, wdot


def eventual(n, mu, ps):
    """Stationary probabilities: a x^2 + b x - (c + x_{i+1}) = 0, positive root."""
    a, b, c = coeffs(mu, ps)
    x = np.zeros(n)
    nxt = 0.0
    for i in range(n - 1, -1, -1):
        d = c + nxt
        x[i] = 0.0 if d == 0 else 2 * d / (b + np.sqrt(b * b + 4 * a * d))
        nxt = x[i]
    return x


def riccati_one(mu, ps, u, t):
    """Exact one-type solution with constant extra removal u (b -> b+u)."""
    a, b, c = coeffs(mu, ps)
    b = b + u
    d = np.sqrt(b * b + 4 * a * c)
    r = 2 * c / (b + d)
    t = np.asarray(t, float)
    return r * (-np.expm1(-d * t)) / (1 + (d - b) / (d + b) * np.exp(-d * t))


def front_loaded(m, T, B, U):
    """Front fill on a uniform calendar mesh: U on early segments, one fractional segment."""
    dt = T / m
    return np.clip((B - np.arange(m) * dt * U) / dt, 0.0, U)


def random_feasible(rng, count, m, T, B, U, kind="mixed"):
    """Random piecewise-constant controls with 0<=u<=U and dt*sum(u)=B (exactly, by bisection)."""
    dt = T / m
    out = np.empty((count, m))
    for r in range(count):
        style = rng.integers(4) if kind == "mixed" else kind
        if style == 0:      # iid uniform shape
            g = rng.random(m)
        elif style == 1:    # random bang-bang support
            g = (rng.random(m) < rng.random()).astype(float) + 1e-3 * rng.random(m)
        elif style == 2:    # smooth random (few Fourier modes)
            tt = np.linspace(0, 1, m)
            g = sum(rng.normal() * np.cos(np.pi * kk * tt + rng.random() * 6.3) for kk in range(4))
            g = g - g.min() + 1e-6
        else:               # near-front-loaded with random perturbation (adversarial)
            g = front_loaded(m, T, B, U) + 0.05 * U * rng.normal(size=m)
        # find shift so that clip(g*s, 0, U) integrates to B
        lo, hi = 0.0, 1.0
        f = lambda sc: dt * np.clip(g * sc + (0 if style != 3 else 0), 0, U).sum()
        if style == 3:
            # additive shift instead of scale for the perturbed front fill
            f = lambda sh: dt * np.clip(g + sh, 0, U).sum()
            lo, hi = -U, U
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) < B else (lo, mid)
            out[r] = np.clip(g + 0.5 * (lo + hi), 0, U)
            continue
        while f(hi) < B:
            hi *= 2
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < B else (lo, mid)
        out[r] = np.clip(g * 0.5 * (lo + hi), 0, U)
    return out
