"""The reference model and the two weight feedforward terms, outside the feedback loop.

The three terms, the same for every controller (none reads the measurement y):
1. "smooth": the reference jumps by metres at once. A third-order filter (the reference model) turns
   the jump into a smooth path, and the controller also gets that path's speed and the thrust its
   acceleration needs.
2. "hover": a constant extra thrust, (true starting mass − m0)·g, so the vehicle starts in balance.
3. "drop": from the release on, a step of thrust that removes the payload weight the loop was told.

`SharedLoop` is not changed. `FeedforwardLoop` holds one and wraps its block:

    block'(e, edot) = block(e, edot + rate) + extra

Before each step it works out the smooth target x1, the rate x2 and the extra thrust, then calls
`inner.step(y, x1)`. The extra thrust is inside the block's output, so the clamping check and the
saturation record see it. With every term off, `with_feedforward` returns the arm itself, so the
plain loop comes out bit for bit the same.

The recorded signals of a step are the inner loop's: `trace.e` is x1 − y, `trace.edot` is −ẏ_f
without the rate, and `trace.u_pd` includes the extra thrust. Every metric is still measured against
the raw target (`exo.r`), by the runner.

This module takes arrays only. It imports no src.plant and no src.scenarios, so no true mass, gust,
noise or delay can reach a controller by data flow; the caller decides what the arrays hold.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np

from src.sim.loop import SharedLoop

TERM_NAMES = ("smooth", "hover", "drop")


@dataclasses.dataclass(frozen=True)
class FeedforwardTerms:
    """Which terms are on, and the two numbers they need: w [rad/s] of the smooth target and m0 [kg].

    The same object serves every arm. `on` is a subset of TERM_NAMES; () means the plain loop.
    """

    on: tuple[str, ...]
    w: float
    m0: float

    def __post_init__(self):
        object.__setattr__(self, "on", tuple(self.on))
        if len(set(self.on)) != len(self.on) or not set(self.on) <= set(TERM_NAMES):
            raise ValueError(f"terms: expected distinct names out of {TERM_NAMES}, got {self.on}")
        for name in ("w", "m0"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
                raise ValueError(f"terms: {name}: expected a finite number > 0, got {value!r}")


class ReferenceModel:
    """The smooth target: a third-order low-pass filter (w/(s + w))³, all states starting at 0.

    Per sample, with the raw target r:
        q  ← q + T_s·w·(r − q)
        x2_new = x2 + T_s·(w²·(q − x1) − 2·w·x2);  acc = (x2_new − x2)/T_s
        x1 ← x1 + T_s·x2_new;  x2 ← x2_new
    x1 is the target [m], x2 its speed [m/s], acc its acceleration [m/s²].
    """

    def __init__(self, w, T_s):
        self._w = float(w)
        self._T_s = float(T_s)
        self.reset()

    def reset(self) -> None:
        """All states back to 0."""
        self._q = self._x1 = self._x2 = 0.0

    def step(self, r):
        """One sample with the raw target r, (S,) or a scalar; returns (x1, x2, acc) of the same shape."""
        w, T_s = self._w, self._T_s
        q = self._q + T_s * w * (r - self._q)
        x2_new = self._x2 + T_s * (w * w * (q - self._x1) - 2.0 * w * self._x2)
        acc = (x2_new - self._x2) / T_s
        self._q, self._x1, self._x2 = q, self._x1 + T_s * x2_new, x2_new
        return self._x1, self._x2, acc


class FeedforwardLoop:
    """One arm's `SharedLoop` with the terms around it. Offers the runner the same `step` and `trace`.

    hover is the constant extra thrust [N], (S,); drops [N] is the extra thrust of the release term on
    the control grid, (S, K): 0 before the release. Both come from the caller and are the same arrays
    for every arm. ValueError if `inner` isn't a SharedLoop or a shape doesn't fit the lanes.
    """

    def __init__(self, inner, terms, hover, drops, *, T_s, lane_shape):
        if not isinstance(inner, SharedLoop):
            raise ValueError(f"inner: expected a SharedLoop, got {type(inner).__name__}")
        S = lane_shape[-1] if lane_shape else None
        if hover.ndim != 1 or drops.ndim != 2 or hover.shape[0] != S or drops.shape[0] != S:
            raise ValueError(f"terms: hover {hover.shape} and drops {drops.shape} do not fit the lanes {lane_shape}; "
                             "expected (S,) and (S, K)")
        self._inner, self._terms, self._hover, self._drops = inner, terms, hover, drops
        self._model = ReferenceModel(terms.w, T_s) if "smooth" in terms.on else None
        self._block = inner._block
        inner._block = self._wrapped  # the one change to the inner loop: its block gets the terms' signals
        self.reset()

    def _wrapped(self, e, edot):
        return self._block(e, edot + self._rate) + self._extra

    @property
    def K_I(self):
        return self._inner.K_I

    @property
    def trace(self):
        """The inner loop's signals of the last step (None before the first)."""
        return self._inner.trace

    @property
    def feedforward_signals(self):
        """(target, rate, extra) of the last step, as the block and the inner loop got them."""
        return self._target, self._rate, self._extra

    def reset(self) -> None:
        """Back to the start: the inner loop, the smooth target and the sample counter."""
        self._inner.reset()
        if self._model is not None:
            self._model.reset()
        self._k = 0
        self._target, self._rate, self._extra = 0.0, 0.0, 0.0

    def step(self, y, r) -> np.ndarray:
        """One control step with the raw target r (S,): returns the command T_c of the lanes.

        ValueError if "smooth" is on and the first target is not 0, since its states start at 0.
        """
        r = np.asarray(r, dtype=np.float64)
        target, rate, extra = r, 0.0, 0.0
        if self._model is not None:
            if self._k == 0 and np.any(r != 0.0):
                raise ValueError(f"smooth target: every reference must start at 0 m, got {r.tolist()}")
            target, rate, acc = self._model.step(r)  # (S,) each
            extra = self._terms.m0 * acc
        if "hover" in self._terms.on:
            extra = extra + self._hover
        if "drop" in self._terms.on:
            extra = extra + self._drops[:, self._k]
        self._target, self._rate, self._extra = target, rate, extra
        T_c = self._inner.step(y, target)
        self._k += 1
        return T_c


def _build_with_feedforward(build, terms, hover, drops, params, ctx, lane_shape):
    """The wrapped arm's `build`: the arm's own loop, wrapped in the terms."""
    inner = build(params, ctx, lane_shape)
    return FeedforwardLoop(inner, terms, hover, drops, T_s=ctx.T_s, lane_shape=lane_shape)


def with_feedforward(arm, terms, hover, drops):
    """`arm` with the terms around its loop; everything else (name, bounds, hash) is the arm's own.

    hover (S,) and drops (S, K) are in N and are copied as read-only float64 arrays. With no term on,
    the arm itself is returned. Nothing here depends on which arm it is: the same arguments give every
    arm the same terms.
    """
    hover = _frozen(hover, "hover")
    drops = _frozen(drops, "drops")
    if not terms.on:
        return arm
    return dataclasses.replace(arm, build=functools.partial(_build_with_feedforward, arm.build, terms, hover, drops))


def _frozen(value, name):
    a = np.array(value, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: expected finite values")
    a.setflags(write=False)
    return a
