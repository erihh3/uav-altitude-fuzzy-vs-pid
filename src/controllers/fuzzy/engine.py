"""Vectorised Mamdani and first-order TSK evaluator of the surface Φ.

The engine reads a system object duck-typed (io.FuzzySystem's fields) and imports nothing from io.py.
It is stateless, does no I/O, and never sees a gain: inputs are already normalised and Φ is
dimensionless.
"""

from __future__ import annotations

import numpy as np

_CHUNK = 8_192  # lanes per pass: (8,192, G) working arrays are 17 MB each at G = 261


def memberships(lcr, x):
    """Degrees of the triangles `lcr` (n, 3) at the points `x` (B,): an array of shape (B, n).

    rise = (x − l)/(c − l) where c > l, else 1; fall = (r − x)/(r − c) where r > c, else 1;
    μ = clip(min(rise, fall), 0, 1). A side of zero width is a shoulder, which stays at 1 beyond
    its peak. The division (not a stored reciprocal) makes μ exactly 1 at a peak and exactly 0 at
    the triangle's own left and right ends. Any shape of `x` works; a trailing axis of n is added.
    """
    lcr = np.asarray(lcr, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)[..., None]  # (B, 1)
    left, peak, right = lcr[:, 0], lcr[:, 1], lcr[:, 2]  # (n,) each
    has_rise, has_fall = peak > left, right > peak  # (n,) each
    rise = np.where(has_rise, (x - left) / np.where(has_rise, peak - left, 1.0), 1.0)  # (B, n)
    fall = np.where(has_fall, (right - x) / np.where(has_fall, right - peak, 1.0), 1.0)  # (B, n)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)  # (B, n)


def evaluate(system, e_n, edot_n):
    """Return Φ(e_n, ė_n) for a system from io.load_system or io.system_from_dict.

    The inputs are normalised, dimensionless array-likes that broadcast against each other; the
    result is float64 with their broadcast shape (0-d for two scalars). Inputs outside the YAML
    universe [lo, hi] are clipped, so ±inf saturates (Φ(sat(·), sat(·))). A NaN
    input gives NaN in its own lane only and raises no floating-point warning: the lane is computed
    on a placeholder and overwritten, so no NaN reaches an operation. Where the total firing
    strength is 0 the output is NaN, also without a warning; a loaded system can't reach this.
    Lanes are evaluated in chunks of at most 8,192 with element-wise operations and per-lane sums
    only, so a lane's value doesn't depend on the lanes beside it.
    """
    e, d = np.broadcast_arrays(np.asarray(e_n, dtype=np.float64), np.asarray(edot_n, dtype=np.float64))
    shape = e.shape  # the broadcast shape
    e, d = e.ravel(), d.ravel()  # (B,) each
    lost = np.isnan(e) | np.isnan(d)  # (B,)
    e = np.clip(np.where(lost, 0.0, e), system.lo, system.hi)  # (B,)
    d = np.clip(np.where(lost, 0.0, d), system.lo, system.hi)  # (B,)

    if system.kind == "mamdani":
        rule_out = np.asarray(system.rule_out).ravel()  # (n*n,), rule (i, j) at i*n + j
        groups = [np.flatnonzero(rule_out == k) for k in range(system.out_mu.shape[0])]  # K index arrays

        def lanes(e_b, d_b):
            return _mamdani(system, groups, e_b, d_b)

    elif system.kind == "tsk":

        def lanes(e_b, d_b):
            return _tsk(system, e_b, d_b)

    else:
        raise ValueError(f"kind: unknown system kind {system.kind!r}")

    phi = np.full(e.size, np.nan)  # (B,)
    for start in range(0, e.size, _CHUNK):
        part = slice(start, start + _CHUNK)
        num, den = lanes(e[part], d[part])  # (b,) each
        np.divide(num, den, out=phi[part], where=den > 0)  # NaN stays where nothing fires
    if system.kind == "tsk" and system.out_clip is not None:
        np.clip(phi, -system.out_clip, system.out_clip, out=phi)  # once, after the weighted average
    phi[lost] = np.nan
    return phi.reshape(shape)


def core_values(system):
    """Φ at the antecedent cores (P_i, P_j): an (n, n) float64 array whose axis 0 is e.

    P = system.in_lcr[:, 1]. With a Ruspini partition only rule (i, j) fires at its core, so for the
    study Mamdani entry (i, j) is M_ij: the evaluator's own centroid of that rule's consequent.
    scripts/derive_tsk_consequents.py builds the TSK planes from it, so a test of the TSK's core
    values must not use it as a reference.
    """
    peaks = np.asarray(system.in_lcr, dtype=np.float64)[:, 1]  # (n,)
    return evaluate(system, peaks[:, None], peaks[None, :])  # (n, 1) with (1, n) gives (n, n)


def d_aff(phi, e_n, edot_n):
    """D_aff: RMS of the residual of the least-squares fit a·e_n + b·ė_n + c to Φ, ÷ RMS of Φ.

    The three array-likes broadcast against each other, and every point counts once; the surfaces are
    (201, 201) with axis 0 = e. 0 means Φ is affine. Raises
    ValueError if Φ has a non-finite value or is identically zero, where the ratio is undefined.
    """
    phi, e, d = np.broadcast_arrays(
        np.asarray(phi, dtype=np.float64), np.asarray(e_n, dtype=np.float64), np.asarray(edot_n, dtype=np.float64)
    )
    phi, e, d = phi.ravel(), e.ravel(), d.ravel()  # (N,) each
    if not np.all(np.isfinite(phi)):
        raise ValueError("phi: has a non-finite value, so D_aff is undefined")
    rms_phi = np.sqrt(np.mean(phi * phi))  # scalar
    if rms_phi == 0.0:
        raise ValueError("phi: identically zero, so D_aff is undefined")
    design = np.column_stack([e, d, np.ones_like(e)])  # (N, 3): columns e_n, ė_n, 1
    coef = np.linalg.lstsq(design, phi, rcond=None)[0]  # (3,): a, b, c
    residual = phi - design @ coef  # (N,)
    return float(np.sqrt(np.mean(residual * residual)) / rms_phi)


def _mamdani(system, groups, e, d):
    """Centroid numerator and denominator (b,) each: min AND, min implication, max aggregation."""
    n = system.in_lcr.shape[0]
    mu_e = memberships(system.in_lcr, e)  # (b, n)
    mu_d = memberships(system.in_lcr, d)  # (b, n)
    alpha = np.minimum(mu_e[:, :, None], mu_d[:, None, :])  # (b, n, n); axis 1 is the e term
    alpha = alpha.reshape(-1, n * n)  # (b, n*n), rule (i, j) at i*n + j, as in `groups`
    agg = np.zeros((e.size, system.u_grid.size))  # (b, G)
    for k, rules in enumerate(groups):
        if rules.size:
            # max_r min(α_r, μ_k) = min(max_r α_r, μ_k) over the rules r that conclude term k.
            a_k = alpha[:, rules].max(axis=1)  # (b,)
            np.maximum(agg, np.minimum(a_k[:, None], system.out_mu[k]), out=agg)  # (b, G)
    return (agg * system.u_grid).sum(axis=1), agg.sum(axis=1)  # (b,), (b,)


def _tsk(system, e, d):
    """Weighted-average numerator and denominator (b,) each: product AND, planes p·e + q·ė + r."""
    mu_e = memberships(system.in_lcr, e)  # (b, n)
    mu_d = memberships(system.in_lcr, d)  # (b, n)
    w = mu_e[:, :, None] * mu_d[:, None, :]  # (b, n, n); axis 1 is the e term
    p, q, r = system.pqr[..., 0], system.pqr[..., 1], system.pqr[..., 2]  # (n, n) each
    num = e * (w * p).sum(axis=(1, 2)) + d * (w * q).sum(axis=(1, 2)) + (w * r).sum(axis=(1, 2))  # (b,)
    return num, w.sum(axis=(1, 2))  # (b,), (b,)
