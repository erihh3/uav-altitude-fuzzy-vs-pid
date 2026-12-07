"""Fixed-step RK4 plant integrator, h = 1 ms, 10 substeps per sample."""

from __future__ import annotations


def rk4_step(f, t, x, h):
    """Return x advanced by one step of size h, where f(t, x) returns dx/dt.

    Classical RK4: four slope evaluations, local error O(h^5), global O(h^4). x is never mutated.
    """
    k1 = f(t, x)
    k2 = f(t + h / 2, x + (h / 2) * k1)
    k3 = f(t + h / 2, x + (h / 2) * k2)
    k4 = f(t + h, x + h * k3)
    return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
