"""The plant: m(t)·z̈ = T − m(t)·g + F_gust(t), its parameters and its batch.

`load_plant` reads configs/plant.yaml into `PlantParams`; `derivatives` and
`advance_sample` integrate one control sample; `PlantBatch` steps (C, S) lanes for the runner.
T_s, h and T_h are not plant parameters: they come from configs/loop.yaml.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import yaml

from src.plant.actuators import thrust_rate
from src.plant.sensors import DelayLine
from src.sim.rk4 import rk4_step

# --- Parameters and loader -----------------------------------------------------------------------

_TOP_KEYS = {"version", "units", "params", "gust", "integrator"}
_LEAF_KEYS = {"value", "unit", "source"}
_SECTION_KEYS = {
    "params": {"m0", "g", "tau_T", "T_min", "T_up_margin", "T_max", "c_drag"},
    "gust": {"a", "f", "A_g", "W_g", "S_levels", "S_switch", "pulse", "scaling", "phases"},
    "integrator": {"method", "input_hold"},
}
# The code implements exactly one form of each; another value would be ignored silently, so reject it.
_CATEGORICAL = {
    ("gust", "pulse"): "raised_cosine_full_width",
    ("gust", "scaling"): "m0_kappa_force",
    ("gust", "phases"): "uniform_0_2pi",
    ("integrator", "method"): "rk4_fixed_step",
    ("integrator", "input_hold"): "zoh_sample_midpoint_gust",
}
_N_SINES = 4  # the gust's four sinusoids, and draw_gust_phases' n
_T_MAX_TOL = 1e-9  # N: T_max must equal m0*g + T_up_margin at full precision


@dataclass(frozen=True)
class PlantParams:
    """The plant parameters from configs/plant.yaml. SI units."""

    version: str
    m0: float
    g: float
    tau_T: float
    T_min: float
    T_max: float
    c_drag: float
    a: tuple
    f: tuple
    A_g: float
    W_g: float
    S_levels: tuple
    S_switch: tuple

    @property
    def feedforward(self) -> float:
        """T_ff = m0·g = 11.772 N, at the nominal mass only (never the true mass)."""
        return self.m0 * self.g

    def dynamics_kwargs(self) -> dict:
        """Keyword arguments of `derivatives` and `advance_sample`: {g, tau_T, T_min, T_max}."""
        return {"g": self.g, "tau_T": self.tau_T, "T_min": self.T_min, "T_max": self.T_max}

    def gust_kwargs(self) -> dict:
        """Keyword arguments of `gust_force`: {m0, a, f, A_g, W_g, S_levels, S_switch}."""
        return {"m0": self.m0, "a": self.a, "f": self.f, "A_g": self.A_g, "W_g": self.W_g,
                "S_levels": self.S_levels, "S_switch": self.S_switch}


def _number(value, where):
    # A bool is an int in Python, and PyYAML reads 1e-3 (no dot) as a string: reject both.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    return float(value)


def _numbers(value, where, length=None):
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError(f"{where}: expected a list of {length or 'some'} numbers, got {value!r}")
    return tuple(_number(v, f"{where}[{i}]") for i, v in enumerate(value))


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _section_values(spec, section):
    """Check one section's leaves ({value, unit, source}, source non-empty) and return its values."""
    body = spec[section]
    if not isinstance(body, Mapping) or set(body) != _SECTION_KEYS[section]:
        keys = sorted(body) if isinstance(body, Mapping) else body
        raise ValueError(f"{section}: expected keys {sorted(_SECTION_KEYS[section])}, got {keys!r}")
    values = {}
    for key, leaf in body.items():
        where = f"{section}.{key}"
        if not isinstance(leaf, Mapping) or set(leaf) != _LEAF_KEYS:
            raise ValueError(f"{where}: expected exactly the keys {sorted(_LEAF_KEYS)}, got {leaf!r}")
        _text(leaf["unit"], f"{where}.unit")
        _text(leaf["source"], f"{where}.source")
        values[key] = leaf["value"]
    return values


def load_plant(path) -> PlantParams:
    """Read and validate the plant file at `path` (str or Path). A violation raises ValueError.

    Validated: the top keys and every section's key set; every leaf is {value, unit, source} with a
    non-empty source; c_drag == 0; T_max == m0·g + T_up_margin; the one implemented pulse,
    scaling, phase law, integrator and input hold.
    """
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    if not isinstance(spec, Mapping) or set(spec) != _TOP_KEYS:
        keys = sorted(spec) if isinstance(spec, Mapping) else spec
        raise ValueError(f"top level: expected keys {sorted(_TOP_KEYS)}, got {keys!r}")
    version = _text(spec["version"], "version")
    if spec["units"] != "SI":
        raise ValueError(f"units: expected 'SI', got {spec['units']!r}")
    raw = {section: _section_values(spec, section) for section in _SECTION_KEYS}
    for (section, key), expected in _CATEGORICAL.items():
        if raw[section][key] != expected:
            raise ValueError(f"{section}.{key}: only {expected!r} is implemented, got {raw[section][key]!r}")

    p = {key: _number(raw["params"][key], f"params.{key}") for key in _SECTION_KEYS["params"]}
    if p["c_drag"] != 0.0:
        raise ValueError(f"params.c_drag: the plant has no drag, got {p['c_drag']!r}")
    hover_plus_margin = p["m0"] * p["g"] + p["T_up_margin"]
    if abs(p["T_max"] - hover_plus_margin) > _T_MAX_TOL:
        raise ValueError(f"params.T_max: expected m0*g + T_up_margin = {hover_plus_margin!r} N, "
                         f"got {p['T_max']!r}")

    gust = raw["gust"]
    a = _numbers(gust["a"], "gust.a", _N_SINES)
    f = _numbers(gust["f"], "gust.f", _N_SINES)
    S_levels = _numbers(gust["S_levels"], "gust.S_levels")
    S_switch = _numbers(gust["S_switch"], "gust.S_switch", len(S_levels) - 1)
    if any(t1 >= t2 for t1, t2 in zip(S_switch, S_switch[1:])):
        raise ValueError(f"gust.S_switch: expected increasing times, got {S_switch!r}")
    return PlantParams(
        version=version, m0=p["m0"], g=p["g"], tau_T=p["tau_T"], T_min=p["T_min"],
        T_max=p["T_max"], c_drag=p["c_drag"], a=a, f=f,
        A_g=_number(gust["A_g"], "gust.A_g"), W_g=_number(gust["W_g"], "gust.W_g"),
        S_levels=S_levels, S_switch=S_switch,
    )


# --- Right-hand side and one control sample ------------------------------------------------------


def derivatives(x, thrust_command, mass, gust_force, *, g, tau_T, T_min, T_max):
    """Return dx/dt for the state x = (z, ż, T), with the same shape as x.

    z̈ = (T − mass·g + gust_force) / mass and
    Ṫ = (sat[T_min, T_max](thrust_command) − T) / tau_T.
    The state's last axis has length 3, so batches of runs can be evaluated in lockstep.
    thrust_command, mass and gust_force are scalars or broadcastable to x.shape[:-1]; an (S,)
    exogenous array aligns with the scenario axis of an (C, S, 3) state.
    """
    x = np.asarray(x, dtype=np.float64)
    z_dot = x[..., 1]
    T = x[..., 2]
    dx = np.empty(x.shape, dtype=np.float64)
    dx[..., 0] = z_dot
    dx[..., 1] = (T - mass * g + gust_force) / mass
    dx[..., 2] = thrust_rate(T, thrust_command, tau_T=tau_T, T_min=T_min, T_max=T_max)
    return dx


def _held_rhs(thrust_command, mass, gust_force, plant_kw):
    """f(t, x) with the command, mass and gust held constant (zero-order hold)."""

    def f(_t, x):
        return derivatives(x, thrust_command, mass, gust_force, **plant_kw)

    return f


def advance_sample(x, thrust_command, mass, gust_sub, *, h, g, tau_T, T_min, T_max,
                   t0=0.0, active=None):
    """Advance x by one control sample of n_sub = gust_sub.shape[-1] RK4 substeps of size h.

    thrust_command and mass are held for the whole sample; gust_sub[..., s] is held over substep s.
    Returns (x_next, z_sub, finite):
    - z_sub[..., s] is z at the START of substep s (z_sub[..., 0] = z_k),
      shape x.shape[:-1] + (n_sub,);
    - finite = isfinite(x_new).all(-1), shape x.shape[:-1];
    - x_next = x_new where active & finite, else x (the lane is frozen). x is never mutated.
    """
    x = np.asarray(x, dtype=np.float64)
    gust_sub = np.asarray(gust_sub, dtype=np.float64)
    n_sub = gust_sub.shape[-1]
    plant_kw = {"g": g, "tau_T": tau_T, "T_min": T_min, "T_max": T_max}
    z_sub = np.empty(x.shape[:-1] + (n_sub,), dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        x_new = x
        for s in range(n_sub):
            z_sub[..., s] = x_new[..., 0]
            f = _held_rhs(thrust_command, mass, gust_sub[..., s], plant_kw)
            x_new = rk4_step(f, t0 + s * h, x_new, h)
        finite = np.isfinite(x_new).all(axis=-1)
        keep = finite if active is None else (np.asarray(active, dtype=bool) & finite)
        x_next = np.where(keep[..., None], x_new, x)
    return x_next, z_sub, finite


# --- Batch plant for the runner ------------------------------------------------------------------

_RATIO_TOL = 1e-9  # T_s/h must be an integer number of substeps to within this


class PlantBatch:
    """Steps (C, S) lanes of the plant in lockstep, one control sample per `apply`.

    Held by the runner only, never by a controller: it owns the true state x (C, S, 3) and the
    exogenous arrays, which carry the S axis only and broadcast over C (no copies):
    mass (S, K) kg, gust (S, n_sub·K) N on the substep grid, noise (S, K) m; n_d is the delay in
    samples and n_sub = T_s/h. x starts at (0, 0, T0), with T0 = plant.feedforward by default.

    Per control step k the calls alternate (RuntimeError otherwise):
    - measure() -> y (C, S): y_k = z_{k−n_d} + noise[:, k], with z_k = x[..., 0] at t_k;
    - apply(T_c, active=None) -> (z_sub (C, S, n_sub), finite (C, S)): n_sub RK4 substeps with
      T_c and mass[:, k] held and gust[:, n_sub·k + s] held over substep s; advances to t_{k+1}.
    A lane that went non-finite is latched: it stays frozen and `finite` stays False for it.
    Inactive or latched lanes keep computing on frozen inputs, so the batch never stops.
    """

    def __init__(self, plant, *, mass, gust, noise, n_d, T_s, h, n_candidates, T0=None):
        mass = np.asarray(mass, dtype=np.float64)
        gust = np.asarray(gust, dtype=np.float64)
        noise = np.asarray(noise, dtype=np.float64)
        if mass.ndim != 2:
            raise ValueError(f"mass: expected shape (S, K), got {mass.shape}")
        S, K = mass.shape
        if noise.shape != (S, K):
            raise ValueError(f"mass and noise: expected the same shape (S, K), "
                             f"got {mass.shape} and {noise.shape}")
        ratio = T_s / h
        n_sub = int(round(ratio))
        if n_sub < 1 or abs(ratio - n_sub) > _RATIO_TOL:
            raise ValueError(f"T_s = {T_s} s is not a whole number of substeps h = {h} s")
        if gust.shape != (S, n_sub * K):
            raise ValueError(f"gust: expected shape {(S, n_sub * K)} (n_sub*K substeps), got {gust.shape}")
        if isinstance(n_candidates, bool) or int(n_candidates) != n_candidates or n_candidates < 1:
            raise ValueError(f"n_candidates must be a positive integer, got {n_candidates!r}")
        C = int(n_candidates)

        self._lanes = (C, S)
        self._K = K
        self._n_sub = n_sub
        self._h = float(h)
        self._mass = mass
        self._gust = gust
        self._noise = noise
        self._dyn = plant.dynamics_kwargs()
        self._delay = DelayLine(n_d, self._lanes)
        self._x = np.zeros((C, S, 3), dtype=np.float64)
        self._x[..., 2] = self._lane_array(plant.feedforward if T0 is None else T0, "T0", np.float64)
        self._finite = np.ones(self._lanes, dtype=bool)  # latched: once False, False for good
        self._k = 0
        self._measured = False

    def _lane_array(self, value, name, dtype):
        # A scalar or exactly (C, S): an (S,) or (C,) array is refused, so it can't meet the wrong axis.
        arr = np.asarray(value, dtype=dtype)
        if arr.ndim == 0:
            return np.broadcast_to(arr, self._lanes)
        if arr.shape != self._lanes:
            raise ValueError(f"{name}: expected a scalar or shape {self._lanes}, got {arr.shape}")
        return arr

    @property
    def k(self) -> int:
        """Index of the next control step: t_k = k·T_s is the time of the current state."""
        return self._k

    def state(self):
        """A copy of the true state x (C, S, 3) = (z, ż, T), for the runner's logging only."""
        return self._x.copy()

    def measure(self):
        """y_k = z_{k−n_d} + noise[:, k] (C, S): the delay line holds noise-free z; noise comes after."""
        if self._measured:
            raise RuntimeError("measure() called twice: call apply() for step k first")
        if self._k >= self._K:
            raise RuntimeError(f"horizon reached: all {self._K} control steps were applied")
        delayed = self._delay.push(self._x[..., 0])  # pushes z_k, returns z_{k−n_d} (0 for k < n_d)
        self._measured = True
        return delayed + self._noise[:, self._k]

    def apply(self, T_c, active=None):
        """Hold T_c (C, S) and mass[:, k] over n_sub substeps; return (z_sub, finite) and advance k.

        active (C, S) bool, or None for all lanes; a lane runs only if active and not latched.
        z_sub[..., s] is z at the start of substep s; finite is the latched finite mask (C, S).
        """
        if not self._measured:
            raise RuntimeError("apply() called before measure() for this step")
        T_c = self._lane_array(T_c, "T_c", np.float64)
        run = self._finite if active is None else self._finite & self._lane_array(active, "active", bool)
        k, n_sub = self._k, self._n_sub
        x_next, z_sub, finite = advance_sample(
            self._x, T_c, self._mass[:, k], self._gust[:, k * n_sub:(k + 1) * n_sub],
            h=self._h, t0=k * n_sub * self._h, active=run, **self._dyn)
        self._x = x_next
        self._finite = self._finite & finite
        self._k += 1
        self._measured = False
        return z_sub, self._finite.copy()
