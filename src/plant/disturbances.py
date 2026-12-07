"""Gust force F_gust(t) and its pulse, with the mass events.

One scenario per call. The gust is a force,
F = m0·kappa_w·[S(t)·Σ a_i sin(2π f_i t + φ_i) + w_g(t)], so a mass change does not rescale it. The raised-cosine pulse is ours, not Liu's Eq. 16.
"""

from __future__ import annotations

import numpy as np

_GRID_TOL = 1e-9  # s: an event time must sit on the control grid to within this


def envelope(t, *, S_levels, S_switch):
    """S(t): S_levels[j] on [S_switch[j-1], S_switch[j]), right-continuous at each switch.

    With the study's values: 0.50 for t < 8, 0.65 for 8 <= t < 16, 0.80 for t >= 16. Shape of t.
    """
    levels = np.asarray(S_levels, dtype=np.float64)
    switch = np.asarray(S_switch, dtype=np.float64)
    if levels.shape != (switch.size + 1,):
        raise ValueError(
            f"need len(S_levels) == len(S_switch) + 1, got {levels.size} and {switch.size}")
    t = np.asarray(t, dtype=np.float64)
    return levels[np.searchsorted(switch, t, side="right")]


def pulse(t, t_c, *, A_g, W_g):
    """Raised cosine w_g(t) = A_g·½·[1 + cos(2π(t − t_c)/W_g)] for |t − t_c| <= W_g/2, else 0.

    A smooth bump of full width W_g with zero slope at both ends. Shape of t.
    """
    dt = np.asarray(t, dtype=np.float64) - t_c
    bump = A_g * 0.5 * (1.0 + np.cos(2.0 * np.pi * dt / W_g))
    return np.where(np.abs(dt) <= 0.5 * W_g, bump, 0.0)


def gust_force(t, phases, kappa_w, t_c, *, m0, a, f, A_g, W_g, S_levels, S_switch):
    """F_gust(t) [N] for one scenario, shape of t.

    F = m0·kappa_w·[S(t)·Σ_i a_i·sin(2π f_i t + φ_i) + pulse(t)]; |F| <= 1.284·kappa_w N with the
    study's values. S(t) scales only the sinusoids; kappa_w scales both terms.
    """
    t = np.asarray(t, dtype=np.float64)
    phases = np.asarray(phases, dtype=np.float64)
    if not (len(a) == len(f) == phases.size):
        raise ValueError(f"need one phase per sinusoid, got {phases.size} for {len(a)} amplitudes")
    sines = np.zeros(t.shape, dtype=np.float64)
    for a_i, f_i, phi_i in zip(a, f, phases):
        sines = sines + a_i * np.sin(2.0 * np.pi * f_i * t + phi_i)
    S = envelope(t, S_levels=S_levels, S_switch=S_switch)
    return m0 * kappa_w * (S * sines + pulse(t, t_c, A_g=A_g, W_g=W_g))


def draw_gust_phases(rng, n=4):
    """φ_i uniform on [0, 2π): the gust stream's ONE draw for a scenario, shape (n,)."""
    return rng.uniform(0.0, 2.0 * np.pi, size=n)


def midpoint_times(n, h):
    """Substep midpoints (i + ½)·h for i = 0…n−1, built from integer indices, shape (n,)."""
    return (np.arange(n) + 0.5) * h


def mass_profile(n_steps, T_s, m_before, m_after=None, t_drop=None):
    """Mass [kg] per control step, shape (n_steps,).

    Constant m_before when t_drop is None. Otherwise mass[k] = m_before for k < k_drop and m_after
    for k >= k_drop, with k_drop = round(t_drop/T_s): a step change with no release impulse.
    ValueError if t_drop is off the T_s grid (beyond 1e-9 s), not inside (0, n_steps·T_s), or if
    only one of m_after and t_drop is given.
    """
    mass = np.full(n_steps, m_before, dtype=np.float64)
    if t_drop is None and m_after is None:
        return mass
    if t_drop is None or m_after is None:
        raise ValueError("m_after and t_drop go together: both None for a constant mass")
    k_drop = int(round(t_drop / T_s))
    if abs(t_drop - k_drop * T_s) > _GRID_TOL:
        raise ValueError(f"t_drop = {t_drop} s is not a multiple of T_s = {T_s} s")
    if not 0 < k_drop < n_steps:
        raise ValueError(f"t_drop = {t_drop} s is not inside (0, {n_steps * T_s}) s")
    mass[k_drop:] = m_after
    return mass
