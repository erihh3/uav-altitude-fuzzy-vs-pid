"""Shared loop elements: filter, clamped integrator, feedforward, saturation, update order.

The one loop of all three controllers; only the block u_PD differs.

- Derivative on the measurement: ė = −ẏ_f, where ẏ_f is a backward-Euler first-order low-pass of the
  slope of y with time constant T_f, so a reference step gives no derivative spike. y₋₁ = y₀, so the
  first filtered derivative is 0.
- Clamping anti-windup (conditional integration): the integral keeps its old value while the
  unsaturated command v, computed with the candidate integral, lies above T_max with e > 0 or below
  T_min with e < 0, i.e. while the error pushes further into the limit.
- Feedforward T_ff = m₀·g, the hover thrust at the nominal mass. It arrives in the
  ControllerContext, whose 4 fields are all a controller ever sees: no mass, state, gust, noise or
  delay can reach it by data flow.

"measure" and "hold" belong to the runner (src/sim/run.py); `SharedLoop.step` does the five middle
steps of UPDATE_ORDER. This module imports no src.plant, src.scenarios or src.sim.run, and
neither it nor a block ever reshapes a parameter: the runner gives (C, 1) arrays once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

UPDATE_ORDER = ("measure", "filter", "error", "arm_block", "integrator_clamp", "command", "hold")

Block = Callable[[np.ndarray, np.ndarray], np.ndarray]  # block(e [m], edot [m/s]) -> u_PD [N]


@dataclass(frozen=True)
class ControllerContext:
    """What every controller may read: sample time and the shared command terms. Exactly these 4
    fields; the runner builds it as (T_s, plant.feedforward, plant.T_min, plant.T_max)."""

    T_s: float
    T_ff: float
    T_min: float
    T_max: float


@dataclass(frozen=True)
class StepTrace:
    """Read-only copies of one step's signals, each with the lane shape: e = r − y, edot = ė,
    u_pd = the block's output, v = the unsaturated command with the candidate integral, I = I_k,
    held = the clamp froze I (bool), pre_sat = T_ff + u_PD + K_I·I_k, T_c = the command."""

    e: np.ndarray
    edot: np.ndarray
    u_pd: np.ndarray
    v: np.ndarray
    I: np.ndarray  # noqa: E741
    held: np.ndarray
    pre_sat: np.ndarray
    T_c: np.ndarray


def _frozen(a, dtype):
    """A read-only copy of `a` as an ndarray (0-d for a scalar), so the trace can't alias the caller."""
    out = np.array(a, dtype=dtype)
    out.flags.writeable = False
    return out


def fuzzy_block(phi, K_e, K_edot, K_u) -> Block:
    """The fuzzy arm's block: u_PD = K_u·Φ(sat(K_e·e), sat(K_ė·ė)), sat clipping to [−1, 1].

    phi is functools.partial(evaluate, system) or any element-wise (e_n, edot_n) -> Φ.
    K_e, K_edot and K_u are floats or (C, 1) arrays, used as given.
    """

    def block(e, edot):
        return K_u * phi(np.clip(K_e * e, -1.0, 1.0), np.clip(K_edot * edot, -1.0, 1.0))

    return block


class SharedLoop:
    """The shared loop for a batch of lanes, with `block` the only arm-specific part.

    K_I and T_f are floats or (C, 1) arrays, used as given; lane_shape is (C, S), or () for the
    single-lane PIL loop. The constructor takes nothing else, so the controller can't read m(t).
    """

    def __init__(self, ctx, block, *, K_I, T_f, lane_shape):
        self._ctx = ctx
        self._block = block
        self._K_I = K_I
        self._T_f = T_f
        self._lane_shape = tuple(lane_shape)
        self.reset()

    @property
    def K_I(self):
        """The integral gain, as given to the constructor."""
        return self._K_I

    @property
    def T_f(self):
        """The derivative filter's time constant [s], as given to the constructor."""
        return self._T_f

    @property
    def trace(self) -> StepTrace | None:
        """The signals of the last step (None before the first step and after `reset`)."""
        return self._trace

    def reset(self) -> None:
        """Back to I = 0, ẏ_f = 0, k = 0; the next step takes y₋₁ = y₀ again."""
        self._I = np.zeros(self._lane_shape)  # integrator state I_{k−1}
        self._ydot_f = np.zeros(self._lane_shape)  # filter state ẏ_f,k−1
        self._y_prev = None  # y_{k−1}
        self._k = 0
        self._trace = None

    def step(self, y, r) -> np.ndarray:
        """One control step: the measurement y (lane shape) and reference r (S,) or (C, S) give T_c,k.

        Returns T_c,k as float64 with the lane shape. Raises ValueError, before any state changes,
        if e = r − y or the command does not have the lane shape.
        """
        ctx = self._ctx
        y = np.array(y, dtype=np.float64)  # a copy: the caller may reuse its buffer for y_{k+1}
        r = np.asarray(r, dtype=np.float64)
        y_prev = y if self._k == 0 else self._y_prev  # y₋₁ = y₀

        # filter: ẏ_f,k = [T_f·ẏ_f,k−1 + (y_k − y_{k−1})] / (T_f + T_s), in exactly this form
        ydot_f = (self._T_f * self._ydot_f + (y - y_prev)) / (self._T_f + ctx.T_s)  # lane shape
        # error: e_k = r_k − y_k; ė_k = −ẏ_f,k
        e = r - y  # lane shape
        edot = -ydot_f  # lane shape
        # arm block
        u_pd = self._block(e, edot)  # lane shape
        # integrator with clamping: v uses the candidate integral I_{k−1} + T_s·e_k
        I_cand = self._I + ctx.T_s * e  # lane shape
        v = ctx.T_ff + u_pd + self._K_I * I_cand  # lane shape
        held = ((v > ctx.T_max) & (e > 0.0)) | ((v < ctx.T_min) & (e < 0.0))  # lane shape, bool
        I = np.where(held, self._I, I_cand)  # noqa: E741
        # command: T_c,k = sat[T_min, T_max](T_ff + u_PD,k + K_I·I_k)
        pre_sat = ctx.T_ff + u_pd + self._K_I * I  # lane shape
        T_c = np.clip(pre_sat, ctx.T_min, ctx.T_max)  # lane shape

        if np.shape(e) != self._lane_shape or np.shape(T_c) != self._lane_shape:
            raise ValueError(f"step: lane shape {self._lane_shape} expected, got e {np.shape(e)} "
                             f"from y {y.shape} and r {r.shape}, and T_c {np.shape(T_c)}")

        self._ydot_f, self._I, self._y_prev = ydot_f, I, y
        self._k += 1
        self._trace = StepTrace(
            e=_frozen(e, np.float64), edot=_frozen(edot, np.float64), u_pd=_frozen(u_pd, np.float64),
            v=_frozen(v, np.float64), I=_frozen(I, np.float64), held=_frozen(held, np.bool_),
            pre_sat=_frozen(pre_sat, np.float64), T_c=_frozen(T_c, np.float64),
        )
        return self._trace.T_c
