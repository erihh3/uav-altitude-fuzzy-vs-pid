"""Reported quantities. All errors use the true altitude z, not the measurement y.

ITAE is the time-weighted integral of absolute error, so an error that dies slowly costs more
than one that dies fast. Censoring: from a failed run's first failing substep i_fail on, the
error counts as e_fail (10 m) to the horizon, so a failed run can't score better than a bounded one.
Command activity V is the total variation of the thrust command per second of simulated time.

In every function, t is the uniform simulation grid starting at t₀ = 0, and r and z are arrays on it.
The ITAE and IAE take one event tuple shared by all leading axes: grouping scenarios by their events
is the runner's job, and the runner passes e_fail = its failure threshold. The per-step and
per-event quantities below the ITAE, IAE and V are overshoot, settling time, peak error, recovery
time, RMS thrust deviation, saturation share and occupancy counts.
"""

from __future__ import annotations

import numpy as np


def _segments(t, event_times):
    """Return (t as float64 (N,), dt, the first index of each segment [0, i_1, …, i_J] as int64 (J+1,)).

    An event's first index is the first sample at or after t_j − dt/2, so an event computed as k·h
    lands on its own sample at any h.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError(f"t: expected a 1-D grid of at least 2 times, got shape {t.shape}")
    events = np.asarray(event_times, dtype=np.float64)
    if events.ndim != 1:
        raise ValueError("event_times: expected one flat tuple of times shared by the leading axes "
                         f"(group scenarios by their events), got shape {events.shape}")
    if not np.all(np.isfinite(events)) or np.any(np.diff(events) <= 0.0):
        raise ValueError(f"event_times: expected finite, strictly increasing times, got {event_times!r}")
    dt = t[1] - t[0]
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.searchsorted(t, events - dt / 2.0)))
    return t, dt, starts


def _abs_error(r, z, n, i_fail, e_fail):
    """|r − z| of shape (..., N); from index i_fail on it is e_fail, whatever r − z holds there."""
    with np.errstate(invalid="ignore"):  # inf − inf after a failure; those samples are replaced below
        err = np.abs(np.asarray(r, dtype=np.float64) - np.asarray(z, dtype=np.float64))
    if err.ndim == 0 or err.shape[-1] != n:
        raise ValueError(f"r, z: expected a last axis of length {n} (the grid t), got shape {err.shape}")
    if i_fail is None:
        return err
    i_fail = np.asarray(i_fail)
    if not np.issubdtype(i_fail.dtype, np.integer):
        raise ValueError(f"i_fail: expected integer substep indices, got dtype {i_fail.dtype}")
    if np.any(i_fail < 0) or np.any(i_fail > n):
        raise ValueError(f"i_fail: expected indices in [0, {n}] ({n} means no failure), got {i_fail!r}")
    failed = np.arange(n) >= i_fail[..., None]  # (..., N); all False where i_fail == N
    return np.where(failed, float(e_fail), err)


def event_relative_itae(t, r, z, event_times, *, i_fail=None, e_fail=10.0):
    """Return Σ_j ∫ from t_j to t_{j+1} of (t − t_j)·|r − z| dt, by the rectangle rule, in m·s².

    event_times holds t₁ … t_J, one tuple shared by the leading axes of r and z; t₀ = t[0] = 0 and
    the last segment ends at the horizon. The time weight restarts at every event, at the segment's
    first sample (t_j itself when t_j is on the grid). r and z broadcast to (..., N); the result has
    shape (...).

    Censoring: from index i_fail on (an int, or an integer array broadcast against the
    leading axes), |r − z| counts as e_fail and whatever z holds there, NaN included, is never read.
    i_fail None or N means no failure.
    """
    t, dt, starts = _segments(t, event_times)
    weight = np.empty_like(t)  # (N,): t − t_j on segment j
    ends = np.append(starts[1:], t.size)
    for a, b in zip(starts, ends):
        weight[a:b] = t[a:b] - t[a]
    err = _abs_error(r, z, t.size, i_fail, e_fail)
    return np.sum(weight * err, axis=-1) * dt


def event_relative_iae(t, r, z, event_times, *, i_fail=None, e_fail=10.0):
    """Return Σ_j ∫ from t_j to t_{j+1} of |r − z| dt, with no time weight, in m·s.

    Arguments, shapes and censoring as in `event_relative_itae`. The segments tile [t₀, T_h), so the
    events don't change the sum; they are still validated, so both metrics accept the same input.
    """
    t, dt, _ = _segments(t, event_times)
    err = _abs_error(r, z, t.size, i_fail, e_fail)
    return np.sum(err, axis=-1) * dt


def command_activity(T_c, t_sim, k_end):
    """Return V = Σ_{k=1}^{k_end−1} |T_c,k − T_c,k−1| / t_sim in N/s .

    T_c has shape (..., K), one command per control step; t_sim (s) and k_end (the number of control
    steps simulated, an int or an integer array) broadcast against the leading axes. There is no
    T_c,−1, so the sum starts at k = 1. Steps k ≥ k_end are never read, so a failed run's frozen or
    NaN commands don't count, and dividing by the time actually simulated keeps an early failure from
    lowering V. ValueError if any t_sim <= 0.
    """
    T_c = np.asarray(T_c, dtype=np.float64)
    if T_c.ndim == 0:
        raise ValueError("T_c: expected an array of shape (..., K)")
    n_steps = T_c.shape[-1]
    t_sim = np.asarray(t_sim, dtype=np.float64)
    if np.any(~(t_sim > 0.0)):
        raise ValueError(f"t_sim: expected simulated times > 0 s, got {t_sim!r}")
    k_end = np.asarray(k_end)
    if not np.issubdtype(k_end.dtype, np.integer):
        raise ValueError(f"k_end: expected integer step counts, got dtype {k_end.dtype}")
    if np.any(k_end < 0) or np.any(k_end > n_steps):
        raise ValueError(f"k_end: expected counts in [0, {n_steps}], got {k_end!r}")
    with np.errstate(invalid="ignore"):  # inf − inf in steps that are masked out below
        jumps = np.abs(np.diff(T_c, axis=-1))  # (..., K−1): jumps[..., k−1] = |T_c,k − T_c,k−1|
    counted = np.arange(1, n_steps) < k_end[..., None]  # k = 1 … k_end − 1
    return np.sum(np.where(counted, jumps, 0.0), axis=-1) / t_sim


# --- Per-step and per-event quantities -----------------------------------------------------------
#
# A segment [t_a, t_b) holds the samples searchsorted(t, t_a − dt/2) up to, not including,
# searchsorted(t, t_b − dt/2). The segment is one for all leading axes, as the ITAE's events
# are; levels (r_before, r_after), i_fail and k_end broadcast against the leading axes, and a 1-D
# input gives a scalar. Failed runs: the time metrics and the peak error read the censored
# error (e_fail from i_fail on); the overshoot reads only the samples before i_fail; the
# per-step command metrics read the simulated steps k < k_end, as V does.


def _segment(t, t_a, t_b, *, closed=False):
    """Return (t as float64 (N,), dt, a, b): the segment's samples are a … b − 1.

    [t_a, t_b) by default; closed=True gives [t_a, t_b], whose last sample is the one at t_b.
    ValueError if the segment is empty or leaves the grid [t[0], t[-1] + dt] by more than dt/2.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError(f"t: expected a 1-D grid of at least 2 times, got shape {t.shape}")
    t_a, t_b = float(t_a), float(t_b)
    dt = t[1] - t[0]
    if not (np.isfinite(t_a) and np.isfinite(t_b) and t_a < t_b):
        raise ValueError(f"segment: expected finite times with start < end, got ({t_a!r}, {t_b!r})")
    if t_a < t[0] - dt / 2.0 or t_b > t[-1] + 1.5 * dt:
        raise ValueError(f"segment ({t_a!r}, {t_b!r}) leaves the grid [{t[0]!r}, {t[-1] + dt!r}]")
    a = int(np.searchsorted(t, t_a - dt / 2.0))
    b = int(np.searchsorted(t, t_b + dt / 2.0 if closed else t_b - dt / 2.0))
    if a >= b:
        raise ValueError(f"segment ({t_a!r}, {t_b!r}) holds no sample of the grid")
    return t, dt, a, b


def _step_levels(r_before, r_after):
    """Return (r_after, Δr) as float64 arrays; ValueError unless every Δr is finite and non-zero."""
    r_before = np.asarray(r_before, dtype=np.float64)
    r_after = np.asarray(r_after, dtype=np.float64)
    delta = np.asarray(r_after - r_before)  # an array even for two scalars, so it can be indexed
    if not np.all(np.isfinite(delta) & (delta != 0.0)):
        raise ValueError("r_before, r_after: expected finite levels with a non-zero step")
    return r_after, delta


def _time_inside(err, band, dt):
    """(the last index of err (..., L) above band, + 1)·dt, shape (...); 0 where no sample is above.

    So the result is 0 if the segment never leaves the band and L·dt, the segment length, if its
    last sample is outside (censoring). band broadcasts against the leading axes.
    """
    with np.errstate(invalid="ignore"):
        outside = err > np.asarray(band)[..., None]  # (..., L)
    length = outside.shape[-1]
    last = length - 1 - np.argmax(outside[..., ::-1], axis=-1)  # (...): the last True, where there is one
    return np.where(outside.any(axis=-1), (last + 1) * dt, 0.0)[()]


def _step_count(k_end, n_steps):
    """k_end as an integer array with every count in [0, n_steps]; ValueError otherwise."""
    k_end = np.asarray(k_end)
    if not np.issubdtype(k_end.dtype, np.integer):
        raise ValueError(f"k_end: expected integer step counts, got dtype {k_end.dtype}")
    if np.any(k_end < 0) or np.any(k_end > n_steps):
        raise ValueError(f"k_end: expected counts in [0, {n_steps}]")
    return k_end


def step_overshoot(t, z, r_before, r_after, t_step, t_end, *, i_fail=None):
    """Return M_p in %: the largest excursion of z beyond r_after, in the step's direction, ÷ |Δr|.

    100·max(0, max over the segment [t_step, t_end) of sgn(Δr)·(z − r_after))/|Δr|, so a response
    that never passes the new reference gives 0. z has shape (..., N); r_before and r_after are
    scalars or broadcast against the leading axes. Only the samples before i_fail count (an int or
    an integer array; None or N means no failure); NaN where the segment has none.
    """
    t, _, a, b = _segment(t, t_step, t_end)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 0 or z.shape[-1] != t.size:
        raise ValueError(f"z: expected a last axis of length {t.size} (the grid t), got shape {z.shape}")
    r_after, delta = _step_levels(r_before, r_after)
    with np.errstate(invalid="ignore"):  # a failed lane's samples, masked out below
        beyond = np.asarray(np.sign(delta))[..., None] * (z[..., a:b] - r_after[..., None])  # (..., L)
    if i_fail is None:
        valid = np.ones(beyond.shape, dtype=bool)
    else:
        i_fail = np.asarray(i_fail)
        if not np.issubdtype(i_fail.dtype, np.integer):
            raise ValueError(f"i_fail: expected integer substep indices, got dtype {i_fail.dtype}")
        if np.any(i_fail < 0) or np.any(i_fail > t.size):
            raise ValueError(f"i_fail: expected indices in [0, {t.size}] ({t.size} means no failure)")
        valid = np.broadcast_to(np.arange(a, b) < i_fail[..., None], beyond.shape)  # (..., L)
    peak = np.max(np.where(valid, beyond, -np.inf), axis=-1)  # (...); −inf where nothing is valid
    percent = 100.0 * np.maximum(peak, 0.0) / np.abs(delta)
    return np.where(valid.any(axis=-1), percent, np.nan)[()]


def settling_time(t, z, r_before, r_after, t_step, t_end, *, i_fail=None, e_fail=10.0):
    """Return t_s in s, measured from the step, within the segment [t_step, t_end).

    It is the time of the first sample after the last one at which |z − r_after| >
    max(0.02·|Δr|, 0.02 m): (that sample's index in the segment + 1)·dt. 0 if z never leaves the
    band; the segment length if the last sample is outside (censored). From i_fail on the
    error counts as e_fail, so a run that failed before t_end has the segment length. Shapes as in
    `step_overshoot`.
    """
    t, dt, a, b = _segment(t, t_step, t_end)
    r_after, delta = _step_levels(r_before, r_after)
    band = np.maximum(0.02 * np.abs(delta), 0.02)
    err = _abs_error(r_after[..., None], z, t.size, i_fail, e_fail)  # (..., N)
    return _time_inside(err[..., a:b], band, dt)


def peak_error(t, r, z, t_a, t_b, *, i_fail=None, e_fail=10.0):
    """Return max |r − z| in m over the closed window t_a ≤ t ≤ t_b (e_drop's window: [15 s, 20 s]).

    r and z broadcast to (..., N). Censored like the ITAE: from i_fail on the error is e_fail.
    """
    t, _, a, b = _segment(t, t_a, t_b, closed=True)
    err = _abs_error(r, z, t.size, i_fail, e_fail)  # (..., N)
    return np.max(err[..., a:b], axis=-1)


def recovery_time(t, r, z, t_event, t_end, *, band=0.05, i_fail=None, e_fail=10.0):
    """Return the time in s after t_event until |r − z| stays ≤ band for the rest of [t_event, t_end).

    The rule of `settling_time` on the error against the reference r (..., N): 0 if the error never
    exceeds the band, the segment length if its last sample does. Censored like the ITAE.
    """
    t, dt, a, b = _segment(t, t_event, t_end)
    band = float(band)
    if not band > 0.0:
        raise ValueError(f"band: expected a value > 0 m, got {band!r}")
    err = _abs_error(r, z, t.size, i_fail, e_fail)  # (..., N)
    return _time_inside(err[..., a:b], np.asarray(band), dt)


def rms_thrust_deviation(T_c, T_ref, k_end):
    """Return U_rms = sqrt(mean over k < k_end of (T_c,k − T_ref)²) in N (T_ref = m₀·g).

    T_c has shape (..., K); k_end (the control steps simulated) broadcasts against the leading
    axes. A command metric, not energy. NaN where k_end = 0: no command was simulated.
    """
    T_c = np.asarray(T_c, dtype=np.float64)
    if T_c.ndim == 0:
        raise ValueError("T_c: expected an array of shape (..., K)")
    n_steps = T_c.shape[-1]
    k_end = _step_count(k_end, n_steps)
    counted = np.arange(n_steps) < k_end[..., None]  # (..., K)
    with np.errstate(invalid="ignore", over="ignore"):  # steps that are masked out below
        squares = np.where(counted, (T_c - T_ref) ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 where k_end = 0
        rms = np.sqrt(np.sum(squares, axis=-1) / k_end)
    return np.where(k_end > 0, rms, np.nan)[()]


def saturation_share(pre_sat, T_min, T_max, k_end):
    """Return the share in % of the steps k < k_end whose unsaturated command lies outside [T_min, T_max].

    pre_sat has shape (..., K); the limits themselves are inside. NaN where k_end = 0.
    """
    pre_sat = np.asarray(pre_sat, dtype=np.float64)
    if pre_sat.ndim == 0:
        raise ValueError("pre_sat: expected an array of shape (..., K)")
    n_steps = pre_sat.shape[-1]
    k_end = _step_count(k_end, n_steps)
    counted = np.arange(n_steps) < k_end[..., None]  # (..., K)
    with np.errstate(invalid="ignore"):
        outside = (pre_sat < T_min) | (pre_sat > T_max)
    hits = np.sum(counted & outside, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = 100.0 * hits / k_end
    return np.where(k_end > 0, share, np.nan)[()]


def occupancy_counts(e_n, edot_n, k_end, *, bins=20):
    """Return the (bins, bins) int64 counts of the controller calls per cell of the input square.

    e_n and edot_n (..., K) are the normalised inputs in [−1, 1]; the steps k < k_end of every
    leading index are pooled. A value x falls in bin min(floor((x + 1)·bins/2), bins − 1), so 1
    belongs to the last bin; the result is indexed [i_e, i_edot]. ValueError if a counted value is
    outside [−1, 1] or not finite.
    """
    if isinstance(bins, bool) or int(bins) != bins or bins < 1:
        raise ValueError(f"bins: expected a positive integer, got {bins!r}")
    bins = int(bins)
    e_n, edot_n = np.broadcast_arrays(np.asarray(e_n, dtype=np.float64), np.asarray(edot_n, dtype=np.float64))
    if e_n.ndim == 0:
        raise ValueError("e_n, edot_n: expected arrays of shape (..., K)")
    k_end = _step_count(k_end, e_n.shape[-1])
    counted = np.broadcast_to(np.arange(e_n.shape[-1]) < k_end[..., None], e_n.shape)  # (..., K)
    index = []
    for name, values in (("e_n", e_n[counted]), ("edot_n", edot_n[counted])):  # 1-D: the counted calls
        if not np.all((values >= -1.0) & (values <= 1.0)):
            raise ValueError(f"{name}: expected normalised inputs in [-1, 1] at every counted step")
        index.append(np.minimum(np.floor((values + 1.0) * (bins / 2.0)).astype(np.int64), bins - 1))
    counts = np.bincount(index[0] * bins + index[1], minlength=bins * bins)
    return counts.reshape(bins, bins).astype(np.int64)
