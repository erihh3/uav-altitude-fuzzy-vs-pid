"""Sampled, delayed, noisy altitude measurement y_k.

y_k = z_{k−n_d} + n_k, with z_j = 0 for j < 0. The delay buffer holds noise-free sampled z; the
noise n_k is added after the delay, at read time.
"""

from __future__ import annotations

import numpy as np

_RATIO_TOL = 1e-9  # samples: d/T_s must be an integer to within this


def n_delay_samples(d, T_s):
    """Delay d [s] as a whole number of samples: 0.04 s -> 4, 0.08 s -> 8 at T_s = 0.01 s.

    ValueError if d is negative or d/T_s is not an integer.
    """
    ratio = d / T_s
    n_d = int(round(ratio))
    if n_d < 0 or abs(ratio - n_d) > _RATIO_TOL:
        raise ValueError(f"delay d = {d} s is not a non-negative multiple of T_s = {T_s} s")
    return n_d


class DelayLine:
    """Ring buffer of exactly n_d samples of z, initialised to z = 0; n_d = 0 passes through.

    push(z_k) returns z_{k−n_d}: it reads slot k mod n_d, then overwrites that slot with z_k.
    The buffer has shape (n_d, *lane_shape), one slot per sample of delay.
    """

    def __init__(self, n_d, lane_shape):
        if isinstance(n_d, bool) or int(n_d) != n_d or n_d < 0:
            raise ValueError(f"n_d must be a non-negative integer, got {n_d!r}")
        self.n_d = int(n_d)
        self.lane_shape = tuple(lane_shape) if np.iterable(lane_shape) else (int(lane_shape),)
        self.buffer = np.zeros((self.n_d, *self.lane_shape), dtype=np.float64)
        self._k = 0  # index of the next sample to push

    def push(self, z_k):
        """Store z_k and return z_{k−n_d} (0 for k < n_d), shape lane_shape, as a new array.

        z_k must broadcast to lane_shape (a scalar fills every lane); ValueError otherwise.
        """
        z_k = np.broadcast_to(np.asarray(z_k, dtype=np.float64), self.lane_shape)
        if self.n_d == 0:
            out = z_k.copy()
        else:
            slot = self._k % self.n_d
            out = self.buffer[slot].copy()  # read before the overwrite: a view would see z_k
            self.buffer[slot] = z_k
        self._k += 1
        return out


def draw_noise(rng, sigma, n_steps):
    """White Gaussian noise n_k ~ N(0, sigma²), independent per sample: the noise stream's ONE draw.

    Shape (n_steps,) [m].
    """
    return sigma * rng.standard_normal(n_steps)
