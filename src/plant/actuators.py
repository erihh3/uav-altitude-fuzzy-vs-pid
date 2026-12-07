"""Total-thrust saturation and the first-order lag."""

from __future__ import annotations

import numpy as np


def saturate(T_c, T_min, T_max):
    """Clip the total-thrust command to the constant range [T_min, T_max] N.

    NaN propagates on purpose: a broken command makes the lane non-finite, and the runner fails it.
    """
    return np.clip(T_c, T_min, T_max)


def thrust_rate(T, T_c, *, tau_T, T_min, T_max):
    """Return dT/dt = (sat(T_c) - T) / tau_T: the first-order lag of the actual thrust T."""
    return (saturate(T_c, T_min, T_max) - T) / tau_T
