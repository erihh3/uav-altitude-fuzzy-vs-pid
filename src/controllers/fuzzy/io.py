"""Load fuzzy-system definitions from YAML, so that nothing is hard-coded.

configs/controllers/mamdani_pdi.yaml and tsk_pdi.yaml show the schema. A violation raises ValueError whose message starts with the offending key. The file holds structure
and the search box (`bounds`) only, never a gain value; `meta` is free-form and ignored.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import yaml

from src.controllers.fuzzy.engine import memberships

# The operators are fixed in advance, so there is no operator library: anything else is rejected.
_OPERATORS = {
    "mamdani": {"and": "min", "implication": "min", "aggregation": "max", "defuzzifier": "centroid"},
    "tsk": {"and": "product", "defuzzifier": "weighted_average"},
}
_REQUIRED = {
    "mamdani": {"type", "input_terms", "output_terms", "output_grid", "operators", "rules"},
    "tsk": {"type", "input_terms", "operators", "rules"},
}
_OPTIONAL = {"mamdani": {"bounds", "meta"}, "tsk": {"output_clip", "bounds", "meta"}}
_RULE_KEYS = {"mamdani": ("e", "edot", "then"), "tsk": ("e", "edot", "p", "q", "r")}
_RUSPINI_TOL = 1e-12  # the input degrees sum to 1 within this at every breakpoint
_GRID_TOL = 1e-9  # (max − min)/step is an integer within this


@dataclass(frozen=True, eq=False)  # eq=False: identity equality and hashing, since fields are arrays
class FuzzySystem:
    """A validated Mamdani or TSK system. Every array is read-only; float64 except rule_out (intp).

    A term's index is its position in the YAML list, and in every 2-D array axis 0 is e and
    axis 1 is ė. The Mamdani-only fields are None for a TSK, and the TSK-only fields for a Mamdani.
    """

    kind: str  # "mamdani" or "tsk"
    in_names: tuple  # n input-term names, shared by e_n and edot_n
    in_lcr: np.ndarray  # (n, 3) left, peak, right; in_lcr[:, 1] is the core vector P
    lo: float  # input universe: the smallest left and the largest right
    hi: float
    out_names: tuple | None  # Mamdani: K output-term names
    out_lcr: np.ndarray | None  # Mamdani: (K, 3)
    rule_out: np.ndarray | None  # Mamdani: (n, n) output-term index of rule (i, j)
    u_grid: np.ndarray | None  # Mamdani: (G,) centroid grid, linspace(min, max, G)
    out_mu: np.ndarray | None  # Mamdani: (K, G) output sets sampled on u_grid
    pqr: np.ndarray | None  # TSK: (n, n, 3) the p, q, r of rule (i, j)
    out_clip: float | None  # TSK: |Φ| clip, or None for no clip


def load_system(path) -> FuzzySystem:
    """Read a Mamdani or TSK definition from `path` (str or Path). A missing file raises FileNotFoundError."""
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    return system_from_dict(spec)


def system_from_dict(spec: dict) -> FuzzySystem:
    """Validate a parsed YAML mapping against the schema and build the system. `spec` is not modified."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"spec: expected a mapping, got {type(spec).__name__}")
    kind = spec.get("type")
    if not isinstance(kind, str) or kind not in _REQUIRED:
        raise _bad("type", f"must be 'mamdani' or 'tsk', got {kind!r}")
    allowed = _REQUIRED[kind] | _OPTIONAL[kind]
    for key in spec:
        if key not in allowed:
            raise _bad(key, f"unknown top-level key for a {kind} system; allowed: {sorted(allowed)}")
    missing = sorted(_REQUIRED[kind] - set(spec))
    if missing:
        raise _bad(missing[0], f"required key is missing from a {kind} system")
    bounds = spec.get("bounds")
    if bounds is not None and not isinstance(bounds, Mapping):
        raise _bad("bounds", f"must be a mapping, got {type(bounds).__name__}")

    in_names, in_lcr = _terms(spec["input_terms"], "input_terms")
    _check_ruspini(in_lcr)
    operators = spec["operators"]
    if not isinstance(operators, Mapping) or dict(operators) != _OPERATORS[kind]:
        raise _bad("operators", f"must be {_OPERATORS[kind]} for a {kind} system, got {operators!r}")

    n = len(in_names)
    fields = dict.fromkeys(("out_names", "out_lcr", "rule_out", "u_grid", "out_mu", "pqr", "out_clip"))
    if kind == "mamdani":
        out_names, out_lcr = _terms(spec["output_terms"], "output_terms")
        u_grid = _grid(spec["output_grid"], out_lcr)
        index = _rules(spec["rules"], kind, in_names, out_names)
        rule_out = np.zeros((n, n), dtype=np.intp)  # every entry is set: _rules checked completeness
        for (i, j), (_, rule) in index.items():
            rule_out[i, j] = out_names.index(rule["then"])
        out_mu = np.ascontiguousarray(memberships(out_lcr, u_grid).T)  # (K, G)
        fields.update(
            out_names=out_names,
            out_lcr=out_lcr,
            rule_out=_frozen(rule_out),
            u_grid=u_grid,
            out_mu=_frozen(out_mu),
        )
    else:
        index = _rules(spec["rules"], kind, in_names, None)
        pqr = np.zeros((n, n, 3))  # every entry is set: _rules checked completeness
        for (i, j), (number, rule) in index.items():
            pqr[i, j] = [_real(rule[key], f"rules[{number}].{key}") for key in ("p", "q", "r")]
        clip = spec.get("output_clip")
        out_clip = None if clip is None else _real(clip, "output_clip")
        if out_clip is not None and not out_clip > 0:
            raise _bad("output_clip", f"must be positive or null, got {clip!r}")
        fields.update(pqr=_frozen(pqr), out_clip=out_clip)

    return FuzzySystem(
        kind=kind,
        in_names=in_names,
        in_lcr=in_lcr,
        lo=float(in_lcr[:, 0].min()),
        hi=float(in_lcr[:, 2].max()),
        **fields,
    )


def _bad(key, message):
    return ValueError(f"{key}: {message}")


def _frozen(array):
    array.setflags(write=False)
    return array


def _real(value, key):
    # A YAML string such as 1e-3 (no dot) or a boolean is rejected, never coerced.
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise _bad(key, f"must be a finite real number, got {type(value).__name__} {value!r}")
    return float(value)


def _terms(terms, key):
    """Names (n,) and read-only (n, 3) triangles, checked: left <= peak <= right, left < right, peaks increasing."""
    if not isinstance(terms, Mapping) or not terms:
        raise _bad(key, "must be a non-empty mapping of name: [left, peak, right]")
    names, rows = [], []
    for name, lcr in terms.items():
        if not isinstance(name, str):
            raise _bad(key, f"term name {name!r} is not a string")
        if not isinstance(lcr, (list, tuple)) or len(lcr) != 3:
            raise _bad(key, f"term {name} must be [left, peak, right], got {lcr!r}")
        left, peak, right = (_real(value, f"{key}.{name}") for value in lcr)
        if not (left <= peak <= right and left < right):
            raise _bad(key, f"term {name} needs left <= peak <= right and left < right, got {list(lcr)}")
        names.append(name)
        rows.append((left, peak, right))
    lcr = np.array(rows, dtype=np.float64)  # (n, 3)
    if np.any(np.diff(lcr[:, 1]) <= 0):
        raise _bad(key, f"terms must be listed by increasing peak, got peaks {lcr[:, 1].tolist()}")
    return tuple(names), _frozen(lcr)


def _check_ruspini(lcr):
    # Between breakpoints every degree is linear, so a sum of 1 at each breakpoint holds everywhere.
    points = np.unique(lcr)  # (P,) every left, peak and right, sorted
    total = memberships(lcr, points).sum(axis=1)  # (P,)
    worst = int(np.argmax(np.abs(total - 1.0)))
    if abs(total[worst] - 1.0) > _RUSPINI_TOL:
        raise _bad(
            "input_terms",
            f"not a Ruspini partition: the degrees sum to {total[worst]:.6g} at {points[worst]:g}, not 1",
        )


def _grid(grid, out_lcr):
    """The read-only centroid grid linspace(min, max, G), G = (max − min)/step + 1."""
    if not isinstance(grid, Mapping) or set(grid) != {"min", "max", "step"}:
        raise _bad("output_grid", f"must be {{min, max, step}}, got {grid!r}")
    low, high, step = (_real(grid[key], f"output_grid.{key}") for key in ("min", "max", "step"))
    if not (step > 0 and high > low):
        raise _bad("output_grid", f"needs step > 0 and max > min, got {dict(grid)}")
    count = (high - low) / step
    if abs(count - round(count)) > _GRID_TOL:
        raise _bad("output_grid", f"(max - min)/step = {count!r} is not an integer")
    if low > out_lcr[:, 0].min() or high < out_lcr[:, 2].max():
        raise _bad("output_grid", f"[{low}, {high}] does not cover every output term")
    return _frozen(np.linspace(low, high, round(count) + 1))  # (G,)


def _rules(rules, kind, in_names, out_names):
    """{(i, j): (number, rule)} with exactly one rule per (e, edot) pair and known term names."""
    if not isinstance(rules, list):
        raise _bad("rules", f"must be a list, got {type(rules).__name__}")
    keys = _RULE_KEYS[kind]
    index = {}
    for number, rule in enumerate(rules):
        if not isinstance(rule, Mapping) or set(rule) != set(keys):
            raise _bad("rules", f"rule {number} must have exactly the keys {list(keys)}, got {rule!r}")
        names = [(rule["e"], in_names), (rule["edot"], in_names)]
        if kind == "mamdani":
            names.append((rule["then"], out_names))
        for name, known in names:
            if not isinstance(name, str) or name not in known:
                raise _bad("rules", f"unknown term {name!r} in rule {number}; known: {list(known)}")
        pair = (in_names.index(rule["e"]), in_names.index(rule["edot"]))
        if pair in index:
            raise _bad("rules", f"duplicate rule for (e, edot) = ({rule['e']}, {rule['edot']}) in rule {number}")
        index[pair] = (number, rule)
    for i, e_name in enumerate(in_names):
        for j, d_name in enumerate(in_names):
            if (i, j) not in index:
                raise _bad("rules", f"missing rule for (e, edot) = ({e_name}, {d_name})")
    return index
