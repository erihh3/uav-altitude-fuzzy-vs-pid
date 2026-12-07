"""Linear phase margin of the sampled loop, for the tuning cost's margin term.

It is a calculation, not a run. The loop is opened at the plant input and read at s = jω:

    L(jω) = C(e^{jωT_s}) · (1 − e^{−jωT_s})/(jωT_s) · e^{−jωd} / (m·(jω)²·(1 + jωτ_T))
    C(z)  = K_p + K_d·(1 − z⁻¹)/(T_f + T_s − T_f·z⁻¹) + K_i·T_s/(1 − z⁻¹)

C(z) is the shared loop's filter and integrator, the middle factor the zero-order hold, then the
pure delay d, the mass m and the thrust lag τ_T. A fuzzy controller enters as its small-signal PID:
K_p = s·K_u·K_e, K_d = s·K_u·K_ė, K_i = K_I, with s the slope of its surface at the origin.

The **phase margin** is 180° plus the phase of L at a frequency where |L| = 1: how much extra lag
the loop can take there before it oscillates by itself. The phase is the continuous one, summed
factor by factor, so a crossover far up the delay's phase roll-off gives a large negative margin and
never wraps back to a harmless value. Every crossover between `w_min` and `w_max` is found; the
smallest margin counts; no crossover is None, or −inf in the batch form. The **gain margin** is the
factor by which the loop gain can grow before the phase at |L| = 1 reaches −180°.
"""

from __future__ import annotations

import math

import numpy as np

TANGENT_SLOPES = {"mamdani": 2.08, "tsk": 2.12}  # the slope of each fuzzy surface at the origin
W_MIN, W_MAX = 0.05, 300.0  # rad/s: the band searched for gain crossovers
N_GRID = 4000  # log-spaced grid points; each crossover is then refined by bisection
_BISECTIONS = 50
NO_CROSSOVER = float("-inf")  # the batch form's value for "no crossover"


def pid_equivalent(arm, params, *, slope=None) -> tuple[float, float, float, float]:
    """(K_p, K_i, K_d, T_f) of one parameter set: the PID's own gains, or a fuzzy arm's small-signal
    ones, K_p = s·K_u·K_e, K_d = s·K_u·K_ė, K_i = K_I. `slope` defaults to the arm's tangent slope.
    """
    if arm == "pid":
        return float(params["K_p"]), float(params["K_i"]), float(params["K_d"]), float(params["T_f"])
    if arm not in TANGENT_SLOPES:
        raise ValueError(f"arm: expected pid, mamdani or tsk, got {arm!r}")
    s = TANGENT_SLOPES[arm] if slope is None else float(slope)
    K_u = float(params["K_u"])
    return s * K_u * float(params["K_e"]), float(params["K_I"]), s * K_u * float(params["K_edot"]), float(params["T_f"])


def pid_equivalent_batch(arm, theta, *, slope=None) -> np.ndarray:
    """The same for θ (C, n) in the arm's parameter order: an array (C, 4) of K_p, K_i, K_d, T_f."""
    theta = np.asarray(theta, dtype=np.float64)
    if arm == "pid":  # K_p, K_i, K_d, T_f
        return theta.copy()
    if arm not in TANGENT_SLOPES:
        raise ValueError(f"arm: expected pid, mamdani or tsk, got {arm!r}")
    s = TANGENT_SLOPES[arm] if slope is None else float(slope)
    K_e, K_edot, K_u, K_I, T_f = (theta[:, i] for i in range(5))  # the fuzzy files' bounds order
    return np.stack([s * K_u * K_e, K_I, s * K_u * K_edot, T_f], axis=1)


def _controller(w, gains, T_s):
    """C(e^{jωT_s}) for w (n,) and gains (..., 4): shape (..., n), complex."""
    K_p, K_i, K_d, T_f = (np.asarray(gains, dtype=np.float64)[..., i, None] for i in range(4))
    zi = np.exp(-1j * w * T_s)  # z⁻¹
    return K_p + K_d * (1.0 - zi) / (T_f + T_s - T_f * zi) + K_i * T_s / (1.0 - zi)


def loop_response(w, gains, mass, delay, *, T_s, tau_T):
    """(ln |L|, continuous phase of L in rad) at w (n,) for gains (..., 4); both of shape (..., n).

    The phase is angle(C) − ω·T_s/2 − ω·d − π − atan(ω·τ_T). Re C > 0 at every frequency (the
    filter and the integrator are positive-real), so angle(C) lies in (−90°, 90°) and needs no
    unwrapping; the hold's phase is −ω·T_s/2 exactly while ω·T_s < 2π.
    """
    w = np.asarray(w, dtype=np.float64)
    if np.any(w <= 0.0) or np.any(w * T_s >= 2.0 * math.pi):
        raise ValueError("w: expected frequencies in (0, 2π/T_s) rad/s")
    C = _controller(w, gains, T_s)
    half = 0.5 * w * T_s
    ln_mag = (np.log(np.abs(C)) + np.log(np.sin(half) / half)  # |hold| = sin(ωT_s/2)/(ωT_s/2)
              - math.log(mass) - 2.0 * np.log(w) - 0.5 * np.log1p((w * tau_T) ** 2))
    phase = np.angle(C) - half - w * delay - math.pi - np.arctan(w * tau_T)
    return ln_mag, phase


def _grid(w_min, w_max, n_grid) -> np.ndarray:
    return np.exp(np.linspace(math.log(w_min), math.log(w_max), n_grid))


def _refine(lo, hi, f_lo, func):
    """Bisection on ln ω for the root of `func` between lo and hi (arrays of one shape)."""
    lo, hi, f_lo = lo.copy(), hi.copy(), f_lo.copy()
    for _ in range(_BISECTIONS):
        mid = np.sqrt(lo * hi)
        f_mid = func(mid)
        left = (f_lo > 0.0) != (f_mid > 0.0)  # the root is in [lo, mid]
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
        f_lo = np.where(left, f_lo, f_mid)
    return np.sqrt(lo * hi)


def crossovers(gains, mass, delay, *, T_s, tau_T, w_min=W_MIN, w_max=W_MAX, n_grid=N_GRID) -> list[tuple[float, float]]:
    """Every gain crossover of one loop in [w_min, w_max]: [(ω_c [rad/s], margin [deg]), ...] by ω_c."""
    gains = np.asarray(gains, dtype=np.float64).reshape(4)
    w = _grid(w_min, w_max, n_grid)
    ln_mag, _ = loop_response(w, gains, mass, delay, T_s=T_s, tau_T=tau_T)
    above = ln_mag > 0.0
    idx = np.flatnonzero(above[:-1] != above[1:])
    out = []
    for i in idx:
        def f(x):
            return loop_response(x, gains, mass, delay, T_s=T_s, tau_T=tau_T)[0]
        w_c = float(_refine(w[i:i + 1], w[i + 1:i + 2], ln_mag[i:i + 1], f)[0])
        phase = float(loop_response(np.array([w_c]), gains, mass, delay, T_s=T_s, tau_T=tau_T)[1][0])
        out.append((w_c, 180.0 + math.degrees(phase)))
    return out


def phase_margin(gains, mass, delay, *, T_s, tau_T, **grid) -> tuple[float, float] | None:
    """(margin [deg], ω_c [rad/s]) of the crossover with the smallest margin; None if there is none."""
    found = crossovers(gains, mass, delay, T_s=T_s, tau_T=tau_T, **grid)
    if not found:
        return None
    w_c, margin = min(found, key=lambda pair: pair[1])
    return margin, w_c


def gain_margin(gains, mass, delay, *, T_s, tau_T, w_min=W_MIN, w_max=W_MAX, n_grid=N_GRID) -> tuple[float, float] | None:
    """(factor, ω [rad/s]): the smallest 1/|L| over the frequencies where the phase falls through −180°.

    A factor above 1 is how much the loop gain can grow; below 1 the linear loop is already past the
    limit. None if the phase never falls through −180° in the band.
    """
    gains = np.asarray(gains, dtype=np.float64).reshape(4)
    w = _grid(w_min, w_max, n_grid)
    ln_mag, phase = loop_response(w, gains, mass, delay, T_s=T_s, tau_T=tau_T)
    g = phase + math.pi
    idx = np.flatnonzero((g[:-1] > 0.0) & (g[1:] <= 0.0))  # falling through −180°
    best = None
    for i in idx:
        def f(x):
            return loop_response(x, gains, mass, delay, T_s=T_s, tau_T=tau_T)[1] + math.pi
        w_180 = float(_refine(w[i:i + 1], w[i + 1:i + 2], g[i:i + 1], f)[0])
        factor = math.exp(-float(loop_response(np.array([w_180]), gains, mass, delay, T_s=T_s, tau_T=tau_T)[0][0]))
        if best is None or factor < best[0]:
            best = (factor, w_180)
    return best


def phase_margin_min(gains, pairs, *, T_s, tau_T, w_min=W_MIN, w_max=W_MAX, n_grid=N_GRID) -> np.ndarray:
    """The smallest phase margin [deg] of C loops over a list of (mass, delay) pairs: shape (C,).

    gains is (C, 4). For each pair every crossover on the grid is refined; a loop with no crossover
    at some pair gets NO_CROSSOVER (−inf). The batch form of `phase_margin`, for the cost term.
    """
    gains = np.asarray(gains, dtype=np.float64)
    if gains.ndim != 2 or gains.shape[1] != 4:
        raise ValueError(f"gains: expected shape (C, 4), got {gains.shape}")
    pairs = [(float(m), float(d)) for m, d in pairs]
    if not pairs:
        raise ValueError("pairs: expected at least one (mass, delay)")
    w = _grid(w_min, w_max, n_grid)
    worst = np.full(gains.shape[0], np.inf)
    for mass, delay in pairs:
        ln_mag, _ = loop_response(w, gains, mass, delay, T_s=T_s, tau_T=tau_T)  # (C, n)
        above = ln_mag > 0.0
        c_idx, i_idx = np.nonzero(above[:, :-1] != above[:, 1:])
        margin = np.full(gains.shape[0], np.inf)
        if c_idx.size:
            g = gains[c_idx]  # (X, 4), one row per crossover

            def f(x, g=g, mass=mass, delay=delay):
                return _rowwise(x, g, mass, delay, T_s, tau_T)[0]

            w_c = _refine(w[i_idx], w[i_idx + 1], ln_mag[c_idx, i_idx], f)  # (X,)
            phase = _rowwise(w_c, g, mass, delay, T_s, tau_T)[1]
            np.minimum.at(margin, c_idx, 180.0 + np.degrees(phase))
        margin[np.isinf(margin)] = NO_CROSSOVER  # no crossover at this pair
        worst = np.minimum(worst, margin)
    return worst


def _rowwise(w, gains, mass, delay, T_s, tau_T):
    """`loop_response` with one frequency per gain row: w (X,), gains (X, 4) -> two arrays (X,)."""
    ln_mag, phase = loop_response(w[:, None], gains, mass, delay, T_s=T_s, tau_T=tau_T)  # (X, 1)
    return ln_mag[:, 0], phase[:, 0]

