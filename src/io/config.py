"""Load the YAML configs and the frozen parameter sets.

`load_loop_config` reads configs/loop.yaml (the shared loop); `load_bounds` reads the `bounds` block
of pid.yaml or of a fuzzy YAML; `load_cost_spec` reads the cost and failure sections of
configs/tuning.yaml, and `load_tuning_spec` its optimiser and budget sections. Each raises
ValueError naming the key on any unknown, missing or mistyped key, and on any descriptive value
other than the one form the code implements, so no key is silently ignored. Hashes come from
src/io/hashing.py and are taken on the same bytes that are parsed. PyYAML safe_load only.

Frozen parameter sets: scripts/freeze.py writes configs/frozen/<arm>_<seed>.yaml with `frozen_text`,
and the test runs read them with `load_frozen`. A frozen set is never regenerated, so the writer
runs the reader's checks first and reads its own text back before it returns it.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.io.hashing import sha256_bytes

_LEAF_KEYS = {"value", "unit", "source"}
_BOUND_KEYS = {"lower", "upper", "unit"}
_INT_TOL = 1e-9  # T_s/h and T_h/T_s must be integers within this

# loop.yaml. The timing leaves are numbers in seconds; every other section must equal the one form
# that src/sim/loop.py and src/sim/run.py implement. update_order equals src.sim.loop.UPDATE_ORDER.
_LOOP_TIMING = ("T_s", "h", "T_h")
_LOOP_FIXED = {
    "hold": "zoh",
    "update_order": ["measure", "filter", "error", "arm_block", "integrator_clamp", "command", "hold"],
    "filter": {"type": "backward_euler_first_order", "input": "measurement",
               "time_constant": "per_arm_T_f", "y_prev_init": "y0", "ydot_f_init": 0.0},
    "error": {"e": "r_minus_y", "edot": "minus_ydot_f"},
    "feedforward": {"type": "nominal_hover", "value": "m0_times_g", "reads_true_mass": False},
    "integrator": {"init": 0.0, "anti_windup": "clamping", "clamp_on": "unsaturated_v_with_candidate"},
    "saturation": {"on": "total_thrust", "limits": "plant_T_min_T_max"},
    "initial_state": {"z": 0.0, "zdot": 0.0, "T": "feedforward", "delay_buffer": 0.0},
}
_LOOP_TOP = {"version", "timing", *_LOOP_FIXED}

# pid.yaml: structure only; nothing else reads it, so load_bounds checks it.
_PID_TOP = {"type", "version", "structure", "bounds"}
_PID_STRUCTURE = {"form": "parallel", "derivative": "shared_filter",
                  "integral": "shared_clamped_integrator", "feedforward": "shared", "saturation": "shared"}

# tuning.yaml: the cost and failure sections, which load_cost_spec reads.
_COST_REQUIRED = {"version", "cost", "failure"}
_COST_UNITS = {"lambda_V": "1", "V_ref": "N/s", "fail_penalty": "1", "J_floor": "1"}
_FAILURE_UNITS = {"error_threshold": "m"}
_FAILURE_FIXED = {"nonfinite": "any_state_or_command", "itae_censor": "error_at_threshold_to_horizon",
                  "V_time": "simulated"}

# tuning.yaml: the optimiser and budget sections, which load_tuning_spec reads. The fixed forms are
# the ones that src/tuning/harness.py implements. `margin_term` and `reads` are read by
# src/tuning/tuning.py.
_TUNING_TOP = _COST_REQUIRED | {"optimiser", "budget", "margin_term", "reads"}
_OPTIMISER_KEYS = {"method", "package", "space", "popsize_rule", "sigma0", "x0", "fixed", "options_passed"}
_OPTIMISER_FIXED = {
    "method": "cma_es_ask_tell",
    "space": "normalised_log10_box",
    "popsize_rule": "4 + floor(3*ln(n))",
    "fixed": {"bounds_handling": "package_bound_transform",
              "stopping": "fixed_generations_package_rules_ignored", "final_mean_evaluated": False},
}
_PACKAGE_KEYS = {"name", "version", "licence"}
_X0_KEYS = {"distribution", "low", "high", "stream"}
_X0_FIXED = {"distribution": "uniform", "stream": "SeedSequence(seed, spawn_key=(0,)) -> PCG64"}
_X0_SPAWN_KEY = (0,)  # the spawn key that the fixed `stream` form names
_OPTION_KEYS = {"popsize", "bounds", "verbose", "verb_log", "verb_disp"}  # pycma gets these, plus seed
_BUDGET_KEYS = {"N", "R", "restart_seeds"}
_SEED_MAX = 2**32 - 1  # the largest seed numpy.random.seed takes, which is where pycma sends it

# configs/frozen/<arm>_<seed>.yaml. Each arm's parameters in its bounds order, which is the order of
# src/sim/run.py's arms: a frozen set holds them in this order and no other.
_FROZEN_VERSION = "frozen_set_1"
_FROZEN_TOP = ("version", "arm", "restart_seed", "params", "x", "bounds", "tuning", "provenance")
_FROZEN_PARAMS = {"pid": ("K_p", "K_i", "K_d", "T_f"),
                  "mamdani": ("K_e", "K_edot", "K_u", "K_I", "T_f"),
                  "tsk": ("K_e", "K_edot", "K_u", "K_I", "T_f")}
_FROZEN_TUNING = ("N", "i_best", "f", "J", "n_fail")
_FROZEN_DIGESTS = ("arm_sha256", "loop_sha256", "plant_sha256", "tuning_sha256", "manifest_sha256",
                   "exo_fingerprint")  # each a full 64-hex sha256
_FROZEN_PROVENANCE = (*_FROZEN_DIGESTS, "cma", "numpy")
_FROZEN_PACKAGES = ("cma", "numpy")  # the provenance entries that are versions; every other one is a digest
# A parameter may lie outside its box by this relative amount: `decode` maps x = 0 or 1 back to a
# bound only to within a few ulps.
_FROZEN_RTOL = 1e-12
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # a key written without quotes


@dataclass(frozen=True)
class LoopConfig:
    """Timing of the shared loop. Tests shorten the horizon with
    dataclasses.replace(cfg, T_h=1.0); K and N follow, and sha256 still names the file read."""

    version: str
    T_s: float
    h: float
    T_h: float
    sha256: str

    @property
    def n_sub(self) -> int:
        """RK4 substeps per control sample, T_s/h (10)."""
        return _whole(self.T_s / self.h, "n_sub", "T_s/h")

    @property
    def K(self) -> int:
        """Control steps per run, T_h/T_s (2,400)."""
        return _whole(self.T_h / self.T_s, "K", "T_h/T_s")

    @property
    def N(self) -> int:
        """RK4 substeps per run, K·n_sub (24,000)."""
        return self.K * self.n_sub


@dataclass(frozen=True)
class CostSpec:
    """J, f and the failure rule; sha256 is that of the whole tuning file."""

    lambda_V: float
    V_ref: float
    fail_penalty: float
    J_floor: float
    error_threshold: float
    sha256: str


@dataclass(frozen=True)
class TuningSpec:
    """Optimiser and budget settings, the same for every arm.

    `options` is the dict pycma gets, as the file holds it; the harness adds only `seed`. N is the
    counted cost evaluations per restart; restart_seeds has R entries. sha256 is that of the whole
    tuning file.
    """

    cma_version: str
    sigma0: float
    x0_low: float
    x0_high: float
    x0_spawn_key: tuple[int, ...]
    options: dict
    N: int
    R: int
    restart_seeds: tuple[int, ...]
    sha256: str
    version: str


@dataclass(frozen=True)
class FrozenSet:
    """One frozen parameter set, configs/frozen/<arm>_<seed>.yaml.

    params is θ_best, the parameter values of the restart's best counted candidate, in the arm's
    parameter order; x is the normalised position the optimiser evaluated (0 = lower bound,
    1 = upper); bounds is the box searched, {name: (lower, upper)}. tuning is {N, i_best, f, J,
    n_fail} of the restart; provenance holds the sha256 of the arm, loop, plant and tuning files and
    of the tuning set's file, the fingerprint of the tuning set's arrays, and the cma and numpy
    versions. sha256 is that of the file's bytes.
    """

    arm: str
    restart_seed: int
    params: dict[str, float]
    x: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    tuning: dict
    provenance: dict
    sha256: str
    version: str = _FROZEN_VERSION


def load_loop_config(path="configs/loop.yaml") -> LoopConfig:
    """Read and validate the shared-loop file. A violation raises ValueError naming the key.

    Validated: the top keys; T_s, h and T_h as {value, unit: s, source}, each > 0; T_s/h and T_h/T_s
    integers within 1e-9; every other section equal to the implemented form (`_LOOP_FIXED`).
    """
    spec, digest = _read(path)
    where = Path(path).name
    _check_keys(spec, _LOOP_TOP, where)
    version = _text(spec["version"], f"{where}: version")
    _check_keys(spec["timing"], set(_LOOP_TIMING), f"{where}: timing")
    timing = {key: _leaf(spec["timing"][key], "s", f"{where}: timing.{key}", positive=True)
              for key in _LOOP_TIMING}
    for key, expected in _LOOP_FIXED.items():
        _check_fixed(spec[key], expected, f"{where}: {key}")
    cfg = LoopConfig(version=version, sha256=digest, **timing)
    _ = cfg.N  # ValueError unless T_s/h and T_h/T_s are whole numbers
    return cfg


def load_bounds(path) -> dict[str, tuple[float, float]]:
    """Return the `bounds` block of pid.yaml or a fuzzy YAML as {name: (lower, upper)}, in file order.

    File order is the parameter order (PID K_p, K_i, K_d, T_f; fuzzy K_e, K_edot, K_u, K_I, T_f).
    Each bound is {lower, upper, unit} with 0 < lower < upper (a log-uniform box). For a file of
    `type: pid`, the other keys are checked too; a fuzzy file's are checked by its own loader.
    """
    spec, _ = _read(path)
    where = Path(path).name
    if not isinstance(spec, Mapping) or "bounds" not in spec:
        raise ValueError(f"{where}: bounds: missing")
    if spec.get("type") == "pid":
        _check_keys(spec, _PID_TOP, where)
        _text(spec["version"], f"{where}: version")
        _check_fixed(spec["structure"], _PID_STRUCTURE, f"{where}: structure")
    body = spec["bounds"]
    if not isinstance(body, Mapping) or not body:
        raise ValueError(f"{where}: bounds: expected a non-empty mapping, got {body!r}")
    bounds = {}
    for name, leaf in body.items():
        at = f"{where}: bounds.{name}"
        if not isinstance(name, str):
            raise ValueError(f"{at}: expected a parameter name, got {name!r}")
        if not isinstance(leaf, Mapping) or set(leaf) != _BOUND_KEYS:
            raise ValueError(f"{at}: expected exactly the keys {sorted(_BOUND_KEYS)}, got {leaf!r}")
        lower = _number(leaf["lower"], f"{at}.lower")
        upper = _number(leaf["upper"], f"{at}.upper")
        _text(leaf["unit"], f"{at}.unit")
        if not 0.0 < lower < upper:
            raise ValueError(f"{at}: expected 0 < lower < upper (a log-uniform box), got ({lower!r}, {upper!r})")
        bounds[name] = (lower, upper)
    return bounds


def load_cost_spec(path="configs/tuning.yaml") -> CostSpec:
    """Read the `version`, `cost` and `failure` sections of the tuning file into a CostSpec.

    Every key inside `cost` and `failure` is checked: numbers as {value, unit, source} with the
    expected unit; the failure rule's forms as implemented (`_FAILURE_FIXED`). The other sections
    are not read here.
    """
    spec, digest = _read(path)
    where = Path(path).name
    if not isinstance(spec, Mapping):
        raise ValueError(f"{where}: expected a mapping at the top level, got {spec!r}")
    missing = sorted(_COST_REQUIRED - set(spec), key=str)
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")
    _text(spec["version"], f"{where}: version")
    _check_keys(spec["cost"], set(_COST_UNITS), f"{where}: cost")
    cost = {key: _leaf(spec["cost"][key], unit, f"{where}: cost.{key}") for key, unit in _COST_UNITS.items()}
    failure = spec["failure"]
    _check_keys(failure, set(_FAILURE_UNITS) | set(_FAILURE_FIXED), f"{where}: failure")
    threshold = _leaf(failure["error_threshold"], "m", f"{where}: failure.error_threshold", positive=True)
    for key, expected in _FAILURE_FIXED.items():
        _check_fixed(failure[key], expected, f"{where}: failure.{key}")
    for key in ("V_ref", "fail_penalty"):
        if cost[key] <= 0.0:
            raise ValueError(f"{where}: cost.{key}: expected a value > 0, got {cost[key]!r}")
    if cost["lambda_V"] < 0.0:
        raise ValueError(f"{where}: cost.lambda_V: expected a value >= 0, got {cost['lambda_V']!r}")
    return CostSpec(**cost, error_threshold=threshold, sha256=digest)


def load_tuning_spec(path="configs/tuning.yaml") -> TuningSpec:
    """Read the `optimiser` and `budget` sections of the tuning file into a TuningSpec.

    A violation raises ValueError naming the key. Validated: the file's top keys and every key of
    the two sections; each fixed form against the one implemented (`_OPTIMISER_FIXED`, `_X0_FIXED`,
    bounds [0.0, 1.0]); N as a multiple of the population size; R equal to the number of restart
    seeds; every seed in 1..2**32 − 1 and not repeated. The package version is only read here: the
    harness compares it with `cma.__version__`, so this module never imports the optimiser. `cost`
    and `failure` are `load_cost_spec`'s; `margin_term` and `reads` are src/tuning/tuning.py's.
    """
    spec, digest = _read(path)
    where = Path(path).name
    _check_keys(spec, _TUNING_TOP, where)
    cma_version, sigma0, x0_low, x0_high, options = _optimiser(spec["optimiser"], f"{where}: optimiser")
    lam = options["popsize"]

    at = f"{where}: budget"
    budget = spec["budget"]
    _check_keys(budget, _BUDGET_KEYS, at)
    N = _integer(budget["N"], f"{at}.N", minimum=1)
    if N % lam != 0:
        raise ValueError(f"{at}.N: {N} is not a multiple of the population size {lam}")
    R = _integer(budget["R"], f"{at}.R", minimum=1)
    restart_seeds = _integers(budget["restart_seeds"], f"{at}.restart_seeds")
    if len(restart_seeds) != R:
        raise ValueError(f"{at}.restart_seeds: expected R = {R} seeds, got {len(restart_seeds)}")
    _check_seeds([(seed, f"{where}: budget.restart_seeds") for seed in restart_seeds])
    return TuningSpec(cma_version=cma_version, sigma0=sigma0, x0_low=x0_low, x0_high=x0_high,
                      x0_spawn_key=_X0_SPAWN_KEY, options=options, N=N, R=R, restart_seeds=restart_seeds,
                      sha256=digest, version=_text(spec["version"], f"{where}: version"))


def frozen_text(*, arm, restart_seed, params, x, bounds, tuning, provenance, version=_FROZEN_VERSION) -> str:
    """The text of one frozen set: one top-level key per line, every value read back bitwise.

    Arguments are FrozenSet's fields without sha256; params, x and bounds in the arm's parameter
    order, bounds as {name: (lower, upper)}. Floats are written as their repr, with ".0" put before
    an exponent that has no dot: PyYAML (YAML 1.1) reads "3e-05" as a string and "3.0e-05" as the
    same float. Strings are double-quoted. The checks of `load_frozen` run on the values first, and
    the text is parsed back and compared bit for bit before it is returned; ValueError otherwise.
    """
    doc = {
        "version": version, "arm": arm, "restart_seed": _as_int(restart_seed, "restart_seed"),
        "params": _as_floats(params, "params"), "x": _as_floats(x, "x"),
        "bounds": {name: [_as_float(v, f"bounds.{name}") for v in _pair(pair, f"bounds.{name}")]
                   for name, pair in _mapping(bounds, "bounds").items()},
        "tuning": {key: _as_float(value, f"tuning.{key}") if key in ("f", "J") else
                   _as_int(value, f"tuning.{key}")
                   for key, value in _mapping(tuning, "tuning").items()},
        "provenance": dict(_mapping(provenance, "provenance")),
    }
    fields = _frozen_fields(doc, "frozen_text")  # the reader's checks, before anything is written
    lines = [f"{key}: {_yaml(fields[key] if key in fields else doc[key])}" for key in _FROZEN_TOP]
    text = "".join(f"{line}\n" for line in lines)
    back = _frozen_fields(yaml.safe_load(text), "frozen_text, read back")
    if _bits(back) != _bits(fields):
        raise ValueError(f"frozen_text: the text does not read back to the same values:\n{text}")
    return text


def load_frozen(path) -> FrozenSet:
    """Read and validate one frozen set written by `frozen_text`; ValueError naming the key otherwise.

    Validated: exactly the top keys and the version; an arm of pid, mamdani or tsk; params, x and
    bounds holding exactly that arm's parameters in its order; every value a finite float (an
    integer, or a string such as an unquoted "3e-05", is refused); x in [0, 1]; bounds
    0 < lower < upper, and each parameter inside its bounds (within 1e-12 relative); tuning
    {N, i_best, f, J, n_fail} with 0 <= i_best < N and n_fail >= 0; provenance with exactly its
    keys, full 64-hex digests and the two package versions.
    """
    doc, digest = _read(path)
    return FrozenSet(**_frozen_fields(doc, Path(path).name), sha256=digest)


# --- Private helpers -----------------------------------------------------------------------------


def _read(path):
    """Return (the parsed YAML, the SHA-256 of the same bytes)."""
    data = Path(path).read_bytes()
    return yaml.safe_load(data), sha256_bytes(data)


def _whole(ratio, name, what):
    n = round(ratio)
    if n < 1 or abs(ratio - n) > _INT_TOL:
        raise ValueError(f"{name}: {what} = {ratio!r} is not a positive integer within {_INT_TOL}")
    return int(n)


def _number(value, where):
    # A bool is an int in Python, and PyYAML reads 1e-3 (no dot) as a string: reject both.
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _integer(value, where, *, minimum=None):
    # A bool is an int in Python, and 504.0 is not an integer here: reject both.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: expected an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where}: expected an integer >= {minimum}, got {value!r}")
    return value


def _integers(value, where, *, minimum=None):
    """Return a non-empty YAML list of integers as a tuple."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: expected a non-empty list of integers, got {value!r}")
    return tuple(_integer(item, where, minimum=minimum) for item in value)


def _optimiser(optimiser, at):
    """(cma_version, sigma0, x0_low, x0_high, options) of the `optimiser` section, every key checked."""
    _check_keys(optimiser, _OPTIMISER_KEYS, at)
    for key, expected in _OPTIMISER_FIXED.items():
        _check_fixed(optimiser[key], expected, f"{at}.{key}")
    package = optimiser["package"]
    _check_keys(package, _PACKAGE_KEYS, f"{at}.package")
    _check_fixed(package["name"], "cma", f"{at}.package.name")
    cma_version = _text(package["version"], f"{at}.package.version")
    _text(package["licence"], f"{at}.package.licence")
    sigma0 = _number(optimiser["sigma0"], f"{at}.sigma0")
    if sigma0 <= 0.0:
        raise ValueError(f"{at}.sigma0: expected a value > 0, got {sigma0!r}")
    x0 = optimiser["x0"]
    _check_keys(x0, _X0_KEYS, f"{at}.x0")
    for key, expected in _X0_FIXED.items():
        _check_fixed(x0[key], expected, f"{at}.x0.{key}")
    x0_low = _number(x0["low"], f"{at}.x0.low")
    x0_high = _number(x0["high"], f"{at}.x0.high")
    if not 0.0 <= x0_low < x0_high <= 1.0:
        raise ValueError(f"{at}.x0: expected 0 <= low < high <= 1, got ({x0_low!r}, {x0_high!r})")
    options = _options(optimiser["options_passed"], f"{at}.options_passed")
    return cma_version, sigma0, x0_low, x0_high, options


def _options(body, where):
    """Return `options_passed` as the dict pycma gets: the file's keys, order and values."""
    _check_keys(body, _OPTION_KEYS, where)
    bounds = body["bounds"]
    # the box is [0, 1] in every coordinate: `decode` accepts nothing else
    if (not isinstance(bounds, list) or len(bounds) != 2
            or [_number(b, f"{where}.bounds") for b in bounds] != [0.0, 1.0]):
        raise ValueError(f"{where}.bounds: only [0.0, 1.0] is implemented, got {bounds!r}")
    options = {key: [0.0, 1.0] if key == "bounds" else _integer(value, f"{where}.{key}")
               for key, value in body.items()}
    if options["popsize"] < 2:
        raise ValueError(f"{where}.popsize: expected an integer >= 2, got {options['popsize']!r}")
    return options


def _check_seeds(seeds):
    """Raise ValueError unless every (seed, key) is usable by the optimiser and not repeated."""
    seen = {}
    for seed, where in seeds:
        if not 1 <= seed <= _SEED_MAX:  # pycma reads a seed of 0 as "seed from the clock"
            raise ValueError(f"{where}: expected a seed in 1..2**32 - 1, got {seed}")
        if seed in seen:
            raise ValueError(f"{where}: seed {seed} is repeated (also under {seen[seed]})")
        seen[seed] = where


# --- Frozen sets: the writer's normalisation, the shared checks, the emitter ---------------------


def _mapping(value, where):
    if not isinstance(value, Mapping):
        raise ValueError(f"frozen_text: {where}: expected a mapping, got {value!r}")
    return value


def _pair(value, where):
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(f"frozen_text: {where}: expected a (lower, upper) pair, got {value!r}")
    return list(value)


def _as_float(value, where) -> float:
    """A writer's real number as a float (numpy scalars included); a bool or a non-number raises."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"frozen_text: {where}: expected a real number, got {value!r}")
    return float(value)


def _as_int(value, where) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"frozen_text: {where}: expected an integer, got {value!r}")
    return int(value)


def _as_floats(body, where) -> dict:
    return {name: _as_float(value, f"{where}.{name}") for name, value in _mapping(body, where).items()}


def _float_value(value, where) -> float:
    # strict on reading: frozen_text writes every float as a float, so an int or a str is an edit
    if not isinstance(value, float) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite float, got {value!r}")
    return value


def _named(body, names, where) -> Mapping:
    if not isinstance(body, Mapping) or list(body) != list(names):
        got = list(body) if isinstance(body, Mapping) else body
        raise ValueError(f"{where}: expected the parameters {list(names)} in this order, got {got!r}")
    return body


def _frozen_fields(doc, where) -> dict:
    """FrozenSet's fields (without sha256) from a parsed frozen file; ValueError naming the key."""
    _check_keys(doc, set(_FROZEN_TOP), where)
    version = doc["version"]
    if version != _FROZEN_VERSION:
        raise ValueError(f"{where}: version: only {_FROZEN_VERSION!r} is implemented, got {version!r}")
    arm = doc["arm"]
    if not isinstance(arm, str) or arm not in _FROZEN_PARAMS:
        raise ValueError(f"{where}: arm: expected one of {sorted(_FROZEN_PARAMS)}, got {arm!r}")
    names = _FROZEN_PARAMS[arm]
    seed = _integer(doc["restart_seed"], f"{where}: restart_seed", minimum=1)
    params = {name: _float_value(value, f"{where}: params.{name}")
              for name, value in _named(doc["params"], names, f"{where}: params").items()}
    x = {name: _float_value(value, f"{where}: x.{name}")
         for name, value in _named(doc["x"], names, f"{where}: x").items()}
    bounds = {}
    for name, pair in _named(doc["bounds"], names, f"{where}: bounds").items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{where}: bounds.{name}: expected [lower, upper], got {pair!r}")
        lower, upper = (_float_value(v, f"{where}: bounds.{name}") for v in pair)
        if not 0.0 < lower < upper:
            raise ValueError(f"{where}: bounds.{name}: expected 0 < lower < upper, got [{lower!r}, {upper!r}]")
        bounds[name] = (lower, upper)
    for name, value in x.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{where}: x.{name}: expected a position in [0, 1], got {value!r}")
    for name, value in params.items():
        lower, upper = bounds[name]
        if not lower * (1.0 - _FROZEN_RTOL) <= value <= upper * (1.0 + _FROZEN_RTOL):
            raise ValueError(f"{where}: params.{name} = {value!r} is outside its bounds [{lower!r}, {upper!r}]")

    body = doc["tuning"]
    _check_keys(body, set(_FROZEN_TUNING), f"{where}: tuning")
    N = _integer(body["N"], f"{where}: tuning.N", minimum=1)
    i_best = _integer(body["i_best"], f"{where}: tuning.i_best", minimum=0)
    if i_best >= N:
        raise ValueError(f"{where}: tuning.i_best: expected an index below N = {N}, got {i_best}")
    tuning = {"N": N, "i_best": i_best,
              "f": _float_value(body["f"], f"{where}: tuning.f"), "J": _float_value(body["J"], f"{where}: tuning.J"),
              "n_fail": _integer(body["n_fail"], f"{where}: tuning.n_fail", minimum=0)}

    body = doc["provenance"]
    _check_keys(body, set(_FROZEN_PROVENANCE), f"{where}: provenance")
    provenance = {}
    for key in _FROZEN_PROVENANCE:
        value = body[key]
        if key not in _FROZEN_PACKAGES and (not isinstance(value, str) or _HEX64.fullmatch(value) is None):
            raise ValueError(f"{where}: provenance.{key}: expected a full 64-hex sha256 (lower case), got {value!r}")
        provenance[key] = _text(value, f"{where}: provenance.{key}")
    return {"version": version, "arm": arm, "restart_seed": seed, "params": params, "x": x, "bounds": bounds,
            "tuning": tuning, "provenance": provenance}


def _yaml(value) -> str:
    """One value in YAML flow style that PyYAML's safe_load reads back to the same Python value."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"frozen_text: no bool or null is written, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"frozen_text: expected a finite float, got {value!r}")
        text = repr(float(value))  # a numpy scalar's repr is "np.float64(...)" under numpy 2
        mantissa, e, exponent = text.partition("e")
        return f"{mantissa}.0e{exponent}" if e and "." not in mantissa else text  # 1e-07 -> 1.0e-07
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, str):
        return json.dumps(value)  # double-quoted, ASCII; JSON's escapes are YAML's
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str) or _PLAIN_KEY.fullmatch(key) is None:
                raise ValueError(f"frozen_text: a key must be a plain name, got {key!r}")
        return "{" + ", ".join(f"{key}: {_yaml(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml(item) for item in value) + "]"
    raise ValueError(f"frozen_text: cannot write {type(value).__name__} {value!r}")


def _bits(value):
    """A comparable form of nested values: a float by its hex, so equal means bit for bit."""
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, Mapping):
        return ("map", [(key, _bits(item)) for key, item in value.items()])  # order counts
    if isinstance(value, (list, tuple)):
        return ("seq", [_bits(item) for item in value])
    return (type(value).__name__, value)


def _check_keys(body, expected, where):
    if not isinstance(body, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {body!r}")
    unknown = sorted((key for key in body if key not in expected), key=str)
    missing = sorted((key for key in expected if key not in body), key=str)
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}")


def _leaf(leaf, unit, where, *, positive=False):
    """Return the value of a {value, unit, source} leaf whose unit is `unit` and source is non-empty."""
    if not isinstance(leaf, Mapping) or set(leaf) != _LEAF_KEYS:
        raise ValueError(f"{where}: expected exactly the keys {sorted(_LEAF_KEYS)}, got {leaf!r}")
    if leaf["unit"] != unit:
        raise ValueError(f"{where}.unit: expected {unit!r}, got {leaf['unit']!r}")
    _text(leaf["source"], f"{where}.source")
    value = _number(leaf["value"], f"{where}.value")
    if positive and value <= 0.0:
        raise ValueError(f"{where}.value: expected a value > 0, got {value!r}")
    return value


def _check_fixed(value, expected, where):
    """Raise ValueError unless `value` equals `expected` key for key, with matching types."""
    if isinstance(expected, Mapping):
        _check_keys(value, set(expected), where)
        for key, sub in expected.items():
            _check_fixed(value[key], sub, f"{where}.{key}")
        return
    if isinstance(expected, bool):
        ok = value is expected
    elif isinstance(expected, float):
        ok = not isinstance(value, bool) and isinstance(value, numbers.Real) and value == expected
    else:  # a string, or a list of strings
        ok = type(value) is type(expected) and value == expected
    if not ok:
        raise ValueError(f"{where}: only {expected!r} is implemented, got {value!r}")
