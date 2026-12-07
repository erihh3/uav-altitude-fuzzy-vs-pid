"""Read and validate the two scenario sets: the tuning set and the test set.

A set file holds parameters and seeds only, never an array: one flow-style YAML line per scenario,
read with `yaml.safe_load`. Every leaf is type-checked: a float must be a YAML float (never an int,
a bool or a string), an int must not be a bool, and every string must be a string, so YAML 1.1
coercion can't pass unnoticed.

- **Tuning set** (24 scenarios, seeds 3001–3024): three reference profiles, two masses, three
  measurement delays, two gust levels.
- **Test set** (300 scenarios, seeds 8001–8300): six cells (three mass families, two reference
  profiles) of 50 seeds each; one family releases its payload at 15 s.

No reference profile, mass, delay, gust level, noise level or seed is in both sets. A set may mix
delays; `delay_groups` splits it into groups of one delay, because the array builder takes one delay
per call.

Stdlib + PyYAML; no numpy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NoReturn

import yaml

from src.io.hashing import read_sums, sha256_bytes

SCHEMA = 1
SCENARIO_DIR = "configs/scenarios"
SUMS = f"{SCENARIO_DIR}/SHA256SUMS"
TUNING_SET, TEST_SET = "tuning", "test"
STEMS = {TUNING_SET: "tuning_set", TEST_SET: "test_set"}  # set -> file stem
PATHS = {name: f"{SCENARIO_DIR}/{stem}.yaml" for name, stem in STEMS.items()}
SEED_RANGES = {TUNING_SET: (3001, 3024), TEST_SET: (8001, 8300)}
_TOP_KEYS = {"schema", "set", "scenarios"}
_SCENARIO_KEYS = {"id", "index", "cell", "seed", "reference", "mass", "gust", "d", "sigma"}
_REFERENCE_KEYS = {"name", "r0", "steps"}
_MASS_KEYS = {"family", "m_before", "m_after", "t_drop"}
_GUST_KEYS = {"kappa_w", "t_c"}


class ManifestError(ValueError):
    """A scenario-set file that breaks the schema, or whose hash is not the listed one."""


@dataclass(frozen=True)
class Scenario:
    """One scenario of a set: its identity, seed and every scenario-varying value."""

    id: str
    index: int
    cell: str
    seed: int
    ref_name: str
    r0: float  # m
    steps: tuple[tuple[float, float], ...]  # ((t [s], dr [m]), ...)
    mass_family: str
    m_before: float  # kg
    m_after: float | None  # kg, after the payload drop; None without a drop
    t_drop: float | None  # s
    kappa_w: float  # 1
    t_c: float  # s, gust pulse centre
    d: float  # s, measurement delay
    sigma: float  # m, noise standard deviation

    @property
    def events(self) -> tuple[float, ...]:
        """The event times t_1 … t_J: the step times and t_drop, sorted.

        t_0 = 0 and t_{J+1} = T_h are not events and are never included.
        """
        times = {t for t, _ in self.steps}
        if self.t_drop is not None:
            times.add(self.t_drop)
        return tuple(sorted(times))

    @property
    def r_end(self) -> float:
        """The reference's end level r0 + Σ dr, in m."""
        return self.r0 + math.fsum(dr for _, dr in self.steps)


@dataclass(frozen=True)
class Manifest:
    """A validated scenario set. `scenarios` are in file order, `index` equal to the position."""

    version: str  # the file stem: "tuning_set" or "test_set"
    set_name: str  # "tuning" | "test"
    scenarios: tuple[Scenario, ...]
    file_sha256: str  # SHA-256 of the file's bytes

    def cells(self) -> dict[str, tuple[int, ...]]:
        """Cell -> the indices of its scenarios, cells in first-appearance order, indices in manifest order."""
        out: dict[str, list[int]] = {}
        for s in self.scenarios:
            out.setdefault(s.cell, []).append(s.index)
        return {cell: tuple(indices) for cell, indices in out.items()}


# --- Leaf checks ------------------------------------------------------------------------------------


def _fail(where: str, message: str) -> NoReturn:
    raise ManifestError(f"{where}: {message}")


def _mapping(value, keys: set[str], where: str) -> Mapping:
    if not isinstance(value, Mapping):
        _fail(where, f"expected a mapping, got {value!r}")
    if not all(isinstance(k, str) for k in value):
        _fail(where, f"every key must be a string, got {sorted(map(repr, value))}")
    unknown, missing = set(value) - keys, keys - set(value)
    if unknown:
        _fail(where, f"unknown key(s) {sorted(unknown)}")
    if missing:
        _fail(where, f"missing key(s) {sorted(missing)}")
    return value


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(where, f"expected a non-empty string, got {value!r}")
    return value


def _int(value, where: str, *, minimum: int) -> int:
    if type(value) is not int:  # rejects bool, float and str
        _fail(where, f"expected an integer, got {value!r}")
    if value < minimum:
        _fail(where, f"expected an integer >= {minimum}, got {value!r}")
    return value


def _float(value, where: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if type(value) is not float:  # rejects int, bool and str: every float is written as repr(float)
        _fail(where, f"expected a float, got {value!r}")
    if not math.isfinite(value):
        _fail(where, f"expected a finite float, got {value!r}")
    if positive and not value > 0.0:
        _fail(where, f"expected a float > 0, got {value!r}")
    if nonnegative and not value >= 0.0:
        _fail(where, f"expected a float >= 0, got {value!r}")
    return value


def _optional_float(value, where: str) -> float | None:
    return None if value is None else _float(value, where, positive=True)


def _steps(value, where: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list):
        _fail(where, f"expected a list of [t, dr] pairs, got {value!r}")
    steps = []
    for j, pair in enumerate(value):
        here = f"{where}[{j}]"
        if not isinstance(pair, list) or len(pair) != 2:
            _fail(here, f"expected [t, dr], got {pair!r}")
        steps.append((_float(pair[0], f"{here}[0]", positive=True), _float(pair[1], f"{here}[1]")))
    times = [t for t, _ in steps]
    if any(t1 >= t2 for t1, t2 in zip(times, times[1:])):
        _fail(where, f"step times must increase strictly, got {times!r}")
    return tuple(steps)


def _scenario(raw, position: int) -> Scenario:
    where = f"scenarios[{position}]"
    raw = _mapping(raw, _SCENARIO_KEYS, where)
    ref = _mapping(raw["reference"], _REFERENCE_KEYS, f"{where}.reference")
    mass = _mapping(raw["mass"], _MASS_KEYS, f"{where}.mass")
    gust = _mapping(raw["gust"], _GUST_KEYS, f"{where}.gust")
    index = _int(raw["index"], f"{where}.index", minimum=0)
    if index != position:
        _fail(f"{where}.index", f"expected the position {position}, got {index}")
    m_after = _optional_float(mass["m_after"], f"{where}.mass.m_after")
    t_drop = _optional_float(mass["t_drop"], f"{where}.mass.t_drop")
    if (m_after is None) != (t_drop is None):
        _fail(f"{where}.mass", "m_after and t_drop are both null or both set")
    return Scenario(
        id=_text(raw["id"], f"{where}.id"),
        index=index,
        cell=_text(raw["cell"], f"{where}.cell"),
        seed=_int(raw["seed"], f"{where}.seed", minimum=1),
        ref_name=_text(ref["name"], f"{where}.reference.name"),
        r0=_float(ref["r0"], f"{where}.reference.r0"),
        steps=_steps(ref["steps"], f"{where}.reference.steps"),
        mass_family=_text(mass["family"], f"{where}.mass.family"),
        m_before=_float(mass["m_before"], f"{where}.mass.m_before", positive=True),
        m_after=m_after,
        t_drop=t_drop,
        kappa_w=_float(gust["kappa_w"], f"{where}.gust.kappa_w", nonnegative=True),
        t_c=_float(gust["t_c"], f"{where}.gust.t_c", positive=True),
        d=_float(raw["d"], f"{where}.d", nonnegative=True),
        sigma=_float(raw["sigma"], f"{where}.sigma", nonnegative=True),
    )


# --- The set file -----------------------------------------------------------------------------------


def _checked(doc) -> tuple[str, tuple[Scenario, ...]]:
    if not isinstance(doc, Mapping) or set(doc) != _TOP_KEYS:
        _fail("top level", f"expected the keys {sorted(_TOP_KEYS)}")
    if type(doc["schema"]) is not int or doc["schema"] != SCHEMA:
        _fail("schema", f"expected {SCHEMA}, got {doc['schema']!r}")
    set_name = doc["set"]
    if set_name not in STEMS:
        _fail("set", f"expected one of {sorted(STEMS)}, got {set_name!r}")
    raw = doc["scenarios"]
    if not isinstance(raw, list) or not raw:
        _fail("scenarios", "expected a non-empty list")
    scenarios = tuple(_scenario(s, i) for i, s in enumerate(raw))
    for field in ("id", "seed"):
        seen: dict = {}
        for s in scenarios:
            value = getattr(s, field)
            if value in seen:
                _fail(f"scenarios[{s.index}].{field}", f"{value!r} repeats scenarios[{seen[value]}]")
            seen[value] = s.index
    first, last = SEED_RANGES[set_name]
    seeds = [s.seed for s in scenarios]
    if seeds != list(range(first, first + len(seeds))) or seeds[-1] > last:
        _fail("scenarios", f"set {set_name!r}: expected the seeds {first}, {first + 1}, ... up to {last} in order")
    if set_name == TUNING_SET and len(scenarios) > 24:
        _fail("scenarios", f"the tuning set has at most 24 scenarios, got {len(scenarios)}")
    if set_name == TEST_SET and len(scenarios) != last - first + 1:
        _fail("scenarios", f"the test set has {last - first + 1} scenarios, got {len(scenarios)}")
    return set_name, scenarios


def validate(doc) -> None:
    """Check a parsed set file against the schema; ManifestError at the first fault.

    Checked: the key sets; schema == 1; the set name; every scenario leaf; no repeated id or seed;
    the set's seed range, in order; at most 24 scenarios in the tuning set; exactly 300 in the test
    set.
    """
    _checked(doc)


def load_manifest(path) -> Manifest:
    """Read and validate the set file at `path`; `file_sha256` is that of the file's bytes.

    Parameters and seeds only: no array is built here.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        doc = yaml.safe_load(data)
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: not valid YAML: {exc}") from None
    set_name, scenarios = _checked(doc)
    if path.stem != STEMS[set_name]:
        raise ManifestError(f"{path}: the file of set {set_name!r} must be named {STEMS[set_name]}.yaml")
    return Manifest(version=path.stem, set_name=set_name, scenarios=scenarios, file_sha256=sha256_bytes(data))


def load_listed_manifest(set_name, *, sums_path=SUMS) -> Manifest:
    """The set `set_name` from its fixed path, refused unless its hash is the one in the sums file."""
    if set_name not in PATHS:
        raise ValueError(f"set_name: expected one of {sorted(PATHS)}, got {set_name!r}")
    manifest = load_manifest(PATHS[set_name])
    if manifest.set_name != set_name:
        raise ManifestError(f"{PATHS[set_name]}: holds set {manifest.set_name!r}, expected {set_name!r}")
    listed = read_sums(sums_path).get(PATHS[set_name])
    if listed != manifest.file_sha256:
        raise ManifestError(f"{PATHS[set_name]}: sha256 {manifest.file_sha256} is not the one listed in "
                            f"{sums_path} ({listed})")
    return manifest


# --- Helpers the runners use --------------------------------------------------------------------------


def delay_groups(manifest) -> list[tuple[float, Manifest]]:
    """Split a set by delay: [(d, sub-manifest), ...] in ascending d, scenarios in manifest order.

    Each sub-manifest keeps the set's version and file hash, so arrays built from it name the file
    they came from; its scenarios keep their own `index` in the whole set.
    """
    by_delay: dict[float, list[Scenario]] = {}
    for s in manifest.scenarios:
        by_delay.setdefault(s.d, []).append(s)
    return [(d, replace(manifest, scenarios=tuple(by_delay[d]))) for d in sorted(by_delay)]
