"""The statistics of the final test, computed from the run table.

Run from the repository root:

    python -m scripts.stats --out outputs/stats_rerun --compare
    python -m scripts.stats --ratios-only --table results/first_test_metrics.csv --out outputs/first_test_rerun --compare

The first command reads results/test_metrics.csv (or --table) and writes five tables and a summary:

- contrasts.csv   the geometric-mean ratio rho of event-relative ITAE (and of IAE) for Mamdani/PID,
                  TSK/PID and TSK/Mamdani, pooled and per cell, each controller's representative, with
                  stratified paired-bootstrap percentile intervals for two bootstrap seeds
- failures.csv    failed runs per parameter set, with Clopper-Pearson intervals
- secondary.csv   the other per-run quantities, per parameter set and cell
- restarts.csv    every restart's value on the tuning set and on the test set
- cross.csv       rho for every pair (fuzzy restart, PID restart)
- summary.json    the verdicts of the decision rule (src/evaluation/decision.py) and the settings

The pairing is by scenario: every controller ran on the same gust, noise and reference arrays. The
bootstrap resamples scenarios within each cell, with the same indices for every controller
(B = 10,000). The two co-primary contrasts (Mamdani/PID, TSK/PID) get two-sided 97.5% intervals
(Bonferroni over the two); TSK/Mamdani gets a one-sided 95% upper bound; per-cell intervals are
two-sided 95%, unadjusted. Direction and size (delta = 5%) are read separately, failures first.

With --compare each written table is compared byte for byte with the stored one under results/.
--ratios-only needs nothing but a run table: it writes contrasts.csv for the table's own
representatives and cells. It serves the first test, whose controllers are not in this repository.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import numbers
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.evaluation.bootstrap import bootstrap_means, geometric_mean_ratio, percentile_interval, stratified_indices
from src.evaluation.decision import DELTA, clopper_pearson, h2_supported, verdict

FROZEN_DIR = "configs/frozen"
TABLE = "results/test_metrics.csv"
STORED = {False: "results/stats", True: "results/first_test_stats"}  # by --ratios-only

ARMS = ("pid", "mamdani", "tsk")
FUZZY = ("mamdani", "tsk")
CONTRASTS = (("mamdani_pid", "mamdani", "pid"), ("tsk_pid", "tsk", "pid"), ("tsk_mamdani", "tsk", "mamdani"))
CO_PRIMARY = ("mamdani_pid", "tsk_pid")
H2_CONTRAST = "tsk_mamdani"  # H2: the TSK is not worse than the Mamdani by more than delta
METRICS = ("itae", "iae")

RESAMPLES = 10_000  # B
BOOT_SEED = 31415
BOOT_SEED_ALT = 27182  # the sensitivity seed
LEVEL_PRIMARY = 0.975  # two-sided, Bonferroni over the two co-primary contrasts
LEVEL_H2 = 0.95  # one-sided upper
LEVEL_CELL = 0.95  # two-sided, unadjusted, labelled so
LEVEL_FAIL = 0.95  # Clopper–Pearson
MAX_LINES = 15

# The run table of scripts/run_test.py, in this column order.
COLUMNS = ("arm", "seed", "representative", "id", "cell", "scenario_seed", "failed", "t_fail", "itae", "iae",
           "V", "U_rms", "sat_pct", "Mp_1", "Mp_2", "ts_1", "ts_2", "e_drop", "t_rec", "t_rec20")
_NUMERIC = COLUMNS[7:]
# The per-run quantities with their units; J is computed, the rest are columns.
QUANTITIES = {"itae": "m·s²", "iae": "m·s", "J": "1", "V": "N/s", "U_rms": "N", "sat_pct": "%", "Mp_1": "%",
              "Mp_2": "%", "ts_1": "s", "ts_2": "s", "e_drop": "m", "t_rec": "s", "t_rec20": "s"}
_SEGMENTED = ("ts_1", "ts_2", "t_rec", "t_rec20")  # censored at their segment's length
_T_REC20_WINDOW = 5.0  # s: t_rec20 runs from t_drop to min(t_drop + 5 s, T_h)
_CENSOR_TOL = 1e-6  # s: the table's times are rounded to 1e-6 s
_FLAGS = {"0": False, "1": True, "False": False, "True": True}

CONTRAST_COLUMNS = ("contrast", "metric", "scope", "n", "rho", "level", "sides", "lo", "hi", "lo_alt", "hi_alt",
                    "win_rate", "n_fail_a", "n_fail_b")
FAILURE_COLUMNS = ("arm", "seed", "representative", "scope", "n", "n_fail", "cp_lo", "cp_hi", "t_fail_min",
                   "t_fail_median", "t_fail_max")
SECONDARY_COLUMNS = ("arm", "seed", "representative", "scope", "quantity", "unit", "n", "n_missing", "n_censored",
                     "mean", "gmean", "median", "q25", "q75")
RESTART_COLUMNS = ("arm", "seed", "representative", "f_T", "J_T", "itae_gmean", "iae_gmean", "J", "V_mean", "n_fail")
CROSS_COLUMNS = ("fuzzy_arm", "fuzzy_seed", "pid_seed", "rho", "win_rate")
_TABLE_COLUMNS = {"contrasts": CONTRAST_COLUMNS, "failures": FAILURE_COLUMNS, "secondary": SECONDARY_COLUMNS,
                  "restarts": RESTART_COLUMNS, "cross": CROSS_COLUMNS}


class TableError(ValueError):
    """The metrics table doesn't hold exactly the manifest's ids, cells and seeds for every set."""


class InputError(ValueError):
    """An input file is missing or disagrees with another."""


@dataclass(frozen=True)
class SetTable:
    """One parameter set's runs, aligned on the manifest's scenario order (arrays (S,), read-only).

    values: column -> float64, NaN where the cell is empty (not applicable) or `nan` (not observed);
    present: column -> bool, False where the cell is empty; failed: bool.
    """

    arm: str
    seed: int
    representative: bool
    values: dict
    present: dict
    failed: np.ndarray


# --- Analysis freeze ---------------------------------------------------------------------------------


def _shown(path) -> str:
    return Path(path).as_posix()


# --- The run table -----------------------------------------------------------------------------------


def read_table(path) -> list[dict]:
    """The rows of a metrics table as dicts of strings; TableError unless its header is `COLUMNS`."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise TableError(f"{_shown(path)}: header {reader.fieldnames} differs from {list(COLUMNS)}")
        rows = []
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise TableError(f"{_shown(path)} line {line}: expected {len(COLUMNS)} fields")
            rows.append(row)
    return rows


def _int(text, where) -> int:
    try:
        return int(text)
    except (TypeError, ValueError):
        raise TableError(f"{where}: expected an integer, got {text!r}") from None


def _flag(text, where) -> bool:
    if text not in _FLAGS:
        raise TableError(f"{where}: expected 0 or 1, got {text!r}")
    return _FLAGS[text]


def _number(text, where) -> float:
    """'' (not applicable) and 'nan' (not observed) give NaN; anything else must parse as a float."""
    if text == "":
        return math.nan
    try:
        return float(text)
    except ValueError:
        raise TableError(f"{where}: expected a number, 'nan' or empty, got {text!r}") from None


def table_arrays(rows, scenarios, sets) -> dict:
    """Align a metrics table on the manifest: {(arm, seed): SetTable}, in the order of `sets`.

    rows: the table's rows as dicts of strings (`read_table`), in any order; scenarios: the
    manifest's scenarios (.id, .cell, .seed) in manifest order; sets: {(arm, seed): is_representative}.
    TableError (a ValueError) unless every (arm, seed, id) occurs exactly once, for exactly these sets
    and the manifest's ids; every row's cell and scenario_seed equal its scenario's; representative
    equals the set's flag; failed is 0 or 1 and a failed run has a finite t_fail; itae and iae are
    finite and > 0 in every row (a failed run's censored values included); every number parses.
    """
    position = {s.id: i for i, s in enumerate(scenarios)}
    if not scenarios or len(position) != len(scenarios):
        raise TableError("scenarios: expected a non-empty manifest with each id once")
    wanted = dict(sets)
    if not wanted:
        raise TableError("sets: expected the frozen sets, got none")
    S = len(scenarios)
    filled = {key: np.zeros(S, dtype=bool) for key in wanted}
    values = {key: {col: np.full(S, np.nan) for col in _NUMERIC} for key in wanted}
    present = {key: {col: np.zeros(S, dtype=bool) for col in _NUMERIC} for key in wanted}
    failed = {key: np.zeros(S, dtype=bool) for key in wanted}
    for line, row in enumerate(rows, start=2):
        where = f"line {line}"
        key = (row["arm"], _int(row["seed"], f"{where}: seed"))
        if key not in wanted:
            raise TableError(f"{where}: set ({key[0]}, {key[1]}) is not one of the {len(wanted)} frozen sets")
        sid = row["id"]
        if sid not in position:
            raise TableError(f"{where}: id {sid!r} is not in the manifest")
        i = position[sid]
        if filled[key][i]:
            raise TableError(f"{where}: ({key[0]}, {key[1]}, {sid}) occurs twice")
        filled[key][i] = True
        scenario = scenarios[i]
        if row["cell"] != scenario.cell:
            raise TableError(f"{where}: {sid} has cell {row['cell']!r}; the manifest says {scenario.cell!r}")
        if _int(row["scenario_seed"], f"{where}: scenario_seed") != scenario.seed:
            raise TableError(f"{where}: {sid} has scenario_seed {row['scenario_seed']}; the manifest says {scenario.seed}")
        if _flag(row["representative"], f"{where}: representative") != wanted[key]:
            raise TableError(f"{where}: representative = {row['representative']} for ({key[0]}, {key[1]}); "
                             "representatives.yaml says otherwise")
        failed[key][i] = _flag(row["failed"], f"{where}: failed")
        for col in _NUMERIC:
            present[key][col][i] = row[col] != ""
            values[key][col][i] = _number(row[col], f"{where}: {col}")
        for col in METRICS:
            x = values[key][col][i]
            if not (math.isfinite(x) and x > 0.0):
                raise TableError(f"{where}: {col} = {row[col]!r}; expected a finite value > 0")
        if failed[key][i] and not math.isfinite(values[key]["t_fail"][i]):
            raise TableError(f"{where}: a failed run without a finite t_fail")
    for key, done in filled.items():
        if not done.all():
            missing = [scenarios[i].id for i in np.flatnonzero(~done)]
            raise TableError(f"set ({key[0]}, {key[1]}): {len(missing)} of {S} ids missing, the first {missing[0]}")
    out = {}
    for key, flag in wanted.items():
        for arr in (*values[key].values(), *present[key].values(), failed[key]):
            arr.flags.writeable = False
        out[key] = SetTable(arm=key[0], seed=key[1], representative=flag, values=values[key],
                            present=present[key], failed=failed[key])
    return out


def log_ratios(data, a, b, metric="itae") -> np.ndarray:
    """d = ln(metric of set a) − ln(metric of set b), run by run in manifest order: (S,).

    a and b are (arm, seed) keys of `table_arrays`' output; the pairing is the manifest's order.
    """
    return np.log(data[a].values[metric]) - np.log(data[b].values[metric])


def run_J(itae, V, *, lambda_V, V_ref) -> np.ndarray:
    """Each run's cost term ln ITAE + λ_V·V/V_ref; a set's J is its mean."""
    return np.log(np.asarray(itae, dtype=float)) + lambda_V * np.asarray(V, dtype=float) / V_ref


def segment_lengths(scenarios, T_h) -> dict:
    """Each scenario's censoring value per segmented quantity: {quantity: (S,) s, NaN = none}.

    ts_j: from step j's time to the scenario's next event (a step or t_drop) or T_h; t_rec: from
    t_drop to T_h; t_rec20: from t_drop to min(t_drop + 5 s, T_h).
    """
    S = len(scenarios)
    out = {q: np.full(S, np.nan) for q in _SEGMENTED}
    for i, s in enumerate(scenarios):
        steps = sorted(t for t, _ in s.steps)
        events = sorted(set(steps) | ({s.t_drop} if s.t_drop is not None else set()))
        for j, name in enumerate(("ts_1", "ts_2")):
            if j < len(steps):
                later = [t for t in events if t > steps[j]]
                out[name][i] = (later[0] if later else T_h) - steps[j]
        if s.t_drop is not None:
            out["t_rec"][i] = T_h - s.t_drop
            out["t_rec20"][i] = min(s.t_drop + _T_REC20_WINDOW, T_h) - s.t_drop
    return out


# --- Statistics --------------------------------------------------------------------------------------


def _statistic(d, cell_index) -> float:
    """ln ρ on the sample itself: bootstrap_means with the identity table (the mean of the cell means)."""
    return float(bootstrap_means(d, np.arange(d.shape[-1])[None, :], cell_index)[0])


def _local(idx, mask) -> np.ndarray:
    """The columns of a cell in the full index table, as positions within that cell: (B, n_c)."""
    cols = np.flatnonzero(mask)  # ascending
    sub = idx[:, cols]  # (B, n_c), positions in the full sample, all of this cell
    local = np.searchsorted(cols, sub)  # (B, n_c) in 0 .. n_c − 1
    if not np.array_equal(cols[local], sub):
        raise RuntimeError("the index table draws outside a cell")
    return local


def cross_ratios(itae, cell_index, *, fuzzy_arms=FUZZY, pid="pid") -> tuple[list[dict], dict]:
    """The restart cross-ratios ρ(fuzzy restart r, PID restart r′), every pair, on one set.

    itae: {(arm, seed): (S,) ITAE in manifest order}; ρ is the pooled statistic (the mean of the cell
    means of the log ratio). Rows: fuzzy_arm, fuzzy_seed, pid_seed, rho, win_rate (%), seeds in
    ascending order. Summary per fuzzy arm: count, min, median, max and below_1 (ρ < 1).
    """
    def seeds(arm):
        return sorted(seed for name, seed in itae if name == arm)

    rows, summary = [], {}
    for arm in fuzzy_arms:
        rhos = []
        for fuzzy_seed in seeds(arm):
            for pid_seed in seeds(pid):
                a, b = itae[(arm, fuzzy_seed)], itae[(pid, pid_seed)]
                rho = math.exp(_statistic(np.log(a) - np.log(b), cell_index))
                rows.append({"fuzzy_arm": arm, "fuzzy_seed": fuzzy_seed, "pid_seed": pid_seed, "rho": rho,
                             "win_rate": 100.0 * float(np.mean(a < b))})
                rhos.append(rho)
        if not rhos:
            raise ValueError(f"cross_ratios: no restarts of {arm} or {pid}")
        summary[arm] = {"count": len(rhos), "min": min(rhos), "median": float(np.median(rhos)), "max": max(rhos),
                        "below_1": sum(rho < 1.0 for rho in rhos)}
    return rows, summary


def _describe(values, censored) -> dict:
    """n, n_missing, n_censored and the summaries of one quantity's applicable values (1-D)."""
    observed = values[np.isfinite(values)]
    out = {"n": int(values.size), "n_missing": int(values.size - observed.size), "n_censored": int(censored),
           "mean": None, "gmean": None, "median": None, "q25": None, "q75": None}
    if observed.size:
        q25, median, q75 = np.quantile(observed, [0.25, 0.5, 0.75], method="linear")
        out.update(mean=float(observed.mean()), median=float(median), q25=float(q25), q75=float(q75))
        if np.all(observed > 0.0):
            out["gmean"] = float(np.exp(np.mean(np.log(observed))))
    return out


def _times(t_fail) -> tuple:
    """(min, median, max) of failure times, or three None without a failure."""
    if t_fail.size == 0:
        return None, None, None
    return float(t_fail.min()), float(np.median(t_fail)), float(t_fail.max())


def _finite_or_none(x):
    return x if x is not None and math.isfinite(x) else None




def _order(values) -> list[str]:
    """The arms in ascending order of `values` ({arm: number}); ties go pid, mamdani, tsk."""
    return sorted(values, key=lambda arm: (values[arm], ARMS.index(arm)))


def _cells(scenarios):
    """(cell names in manifest order, cell_index (S,), [(scope, mask)] with "pooled" first)."""
    S = len(scenarios)
    cell_names = list(dict.fromkeys(s.cell for s in scenarios))  # manifest order
    cell_index = np.array([cell_names.index(s.cell) for s in scenarios], dtype=np.int64)  # (S,)
    scopes = [("pooled", np.ones(S, dtype=bool))] + [(name, cell_index == c) for c, name in enumerate(cell_names)]
    if np.bincount(cell_index).min() < 2:
        raise ValueError("an interval needs at least 2 runs in every cell")
    return cell_names, cell_index, scopes


def contrast_rows(data, cell_index, scopes, rep, tables, seeds) -> list[dict]:
    """The contrasts table: one index table per seed serves every contrast, metric and cell."""
    contrasts = []
    for name, a_arm, b_arm in CONTRASTS:
        A, Bs = data[rep[a_arm]], data[rep[b_arm]]
        for metric in METRICS:
            a, b = A.values[metric], Bs.values[metric]  # (S,), (S,)
            d = log_ratios(data, rep[a_arm], rep[b_arm], metric)  # (S,)
            for scope, mask in scopes:
                n = int(mask.sum())
                if scope == "pooled":
                    rho = math.exp(_statistic(d, cell_index))
                    level, sides = (LEVEL_H2, "upper") if name == H2_CONTRAST else (LEVEL_PRIMARY, "two")
                else:
                    rho = geometric_mean_ratio(a[mask], b[mask])
                    level, sides = LEVEL_CELL, "two"
                bounds = {seed: (None, None) for seed in seeds}
                for seed in seeds:
                    if scope == "pooled":
                        means = bootstrap_means(d, tables[seed], cell_index)  # (B,)
                    else:
                        means = bootstrap_means(d[mask], _local(tables[seed], mask),
                                                np.zeros(n, dtype=np.int64))  # (B,)
                    bounds[seed] = percentile_interval(np.exp(means), level=level, sides=sides)
                contrasts.append({
                    "contrast": name, "metric": metric, "scope": scope, "n": n, "rho": rho,
                    "level": level, "sides": sides,
                    "lo": bounds[seeds[0]][0], "hi": bounds[seeds[0]][1],
                    "lo_alt": bounds[seeds[1]][0], "hi_alt": bounds[seeds[1]][1],
                    "win_rate": 100.0 * float(np.mean(a[mask] < b[mask])),
                    "n_fail_a": int(A.failed[mask].sum()), "n_fail_b": int(Bs.failed[mask].sum())})
    return contrasts


def _representatives(data, representatives) -> dict:
    rep = {arm: (arm, representatives[arm]) for arm in ARMS}
    for key in rep.values():
        if key not in data or not data[key].representative:
            raise ValueError(f"representative {key} is not a representative set of the table")
    return rep


def analyse(data, scenarios, *, representatives, t_restarts, lambda_V, V_ref, T_h,
            B=RESAMPLES, seeds=(BOOT_SEED, BOOT_SEED_ALT), delta=DELTA) -> dict:
    """All the tables and the summary for one run table; nothing is read or written here.

    data: `table_arrays`' output; scenarios: the set's (.id, .cell, .seed, .steps, .t_drop), in
    manifest order; representatives: {arm: seed}; t_restarts: {(arm, seed): {"f": f, "J": J}} on the
    tuning set; lambda_V, V_ref: the cost's; T_h: the horizon (s); seeds: (primary, sensitivity).
    Returns {contrasts, failures, secondary, restarts, cross: lists of row dicts; summary: dict}.
    """
    if len(seeds) != 2:
        raise ValueError(f"seeds: expected (primary, sensitivity), got {seeds!r}")
    S = len(scenarios)
    cell_names, cell_index, scopes = _cells(scenarios)
    rep = _representatives(data, representatives)
    tables = {seed: stratified_indices(cell_index, B=B, seed=seed) for seed in seeds}

    contrasts = contrast_rows(data, cell_index, scopes, rep, tables, seeds)
    changes = [abs(row[k] - row[f"{k}_alt"]) for row in contrasts for k in ("lo", "hi")
               if row[k] is not None and row[f"{k}_alt"] is not None]
    max_bound_change = max(changes) if changes else None

    # Failures, every set and scope.
    failures = []
    rep_failures = {}
    for key, st in data.items():
        t_fail = st.values["t_fail"]
        for scope, mask in scopes:
            k, n = int(st.failed[mask].sum()), int(mask.sum())
            cp = clopper_pearson(k, n, level=LEVEL_FAIL)
            t_min, t_med, t_max = _times(t_fail[mask & st.failed])
            row = {"arm": st.arm, "seed": st.seed, "representative": st.representative, "scope": scope, "n": n,
                   "n_fail": k, "cp_lo": cp[0], "cp_hi": cp[1], "t_fail_min": t_min, "t_fail_median": t_med,
                   "t_fail_max": t_max}
            failures.append(row)
            if st.representative and scope == "pooled":
                rep_failures[st.arm] = {"seed": st.seed, "k": k, "n": n, "cp_lo": cp[0], "cp_hi": cp[1],
                                        "t_fail_min": t_min, "t_fail_median": t_med, "t_fail_max": t_max}

    # Secondary quantities, every set and scope (long form), and the restart table.
    segments = segment_lengths(scenarios, T_h)
    secondary, restarts, set_J, set_itae = [], [], {}, {}
    for key, st in data.items():
        J_runs = run_J(st.values["itae"], st.values["V"], lambda_V=lambda_V, V_ref=V_ref)  # (S,)
        series = {q: (st.values[q], st.present[q]) for q in QUANTITIES if q != "J"}
        series["J"] = (J_runs, st.present["V"])
        for scope, mask in scopes:
            for q, unit in QUANTITIES.items():
                vals, applies = series[q]
                applies = applies & mask  # (S,)
                if q in _SEGMENTED:
                    censored = applies & np.isfinite(vals) & (vals >= segments[q] - _CENSOR_TOL)
                else:
                    censored = applies & st.failed
                secondary.append({"arm": st.arm, "seed": st.seed, "representative": st.representative,
                                  "scope": scope, "quantity": q, "unit": unit,
                                  **_describe(vals[applies], censored.sum())})
        itae_gmean = float(np.exp(np.mean(np.log(st.values["itae"]))))
        set_J[key] = float(np.mean(J_runs))
        set_itae[key] = itae_gmean
        restarts.append({"arm": st.arm, "seed": st.seed, "representative": st.representative,
                         "f_T": t_restarts[key]["f"], "J_T": t_restarts[key]["J"], "itae_gmean": itae_gmean,
                         "iae_gmean": float(np.exp(np.mean(np.log(st.values["iae"])))), "J": set_J[key],
                         "V_mean": float(np.mean(st.values["V"])), "n_fail": int(st.failed.sum())})

    cross, cross_summary = cross_ratios({key: st.values["itae"] for key, st in data.items()}, cell_index)

    # Summary: the verdicts, H2, the bootstrap-seed sensitivity and the orders.
    pooled = {(row["contrast"], row["metric"]): row for row in contrasts if row["scope"] == "pooled"}
    summary_contrasts = {}
    for name in CO_PRIMARY:
        a_arm, b_arm = next((a, b) for c, a, b in CONTRASTS if c == name)
        row = pooled[(name, "itae")]
        found = verdict(row["rho"], row["lo"], row["hi"], n_fail_a=row["n_fail_a"], n_fail_b=row["n_fail_b"],
                        n=row["n"], delta=delta)
        summary_contrasts[name] = {
            "rho": row["rho"], "lo": row["lo"], "hi": row["hi"], "level": row["level"],
            "direction": found["direction"], "size": found["size"], "key": found["key"], "qualifier": found["qualifier"],
            "failures": {"a": {"arm": a_arm, **rep_failures[a_arm]}, "b": {"arm": b_arm, **rep_failures[b_arm]}}}
    h2_row = pooled[(H2_CONTRAST, "itae")]
    h2 = {"rho": h2_row["rho"], "upper": h2_row["hi"], "level": h2_row["level"],
          "supported": h2_supported(h2_row["hi"], delta=delta)}
    iae = {name: {"rho": pooled[(name, "iae")]["rho"], "lo": pooled[(name, "iae")]["lo"],
                  "hi": pooled[(name, "iae")]["hi"]} for name, _, _ in CONTRASTS}
    rep_J = {arm: set_J[rep[arm]] for arm in ARMS}
    orders = {"tuning_set_by_f": _order({arm: t_restarts[rep[arm]]["f"] for arm in ARMS}),
              "test_set_by_itae": _order({arm: set_itae[rep[arm]] for arm in ARMS}),
              "test_set_by_J": _order(rep_J) if all(math.isfinite(x) for x in rep_J.values()) else None}
    summary = {
        "rows": len(data) * S, "sets": len(data), "scenarios": S, "cells": cell_names, "B": B,
        "seeds": {"primary": seeds[0], "sensitivity": seeds[1]}, "delta": delta,
        "levels": {"co_primary": [LEVEL_PRIMARY, "two"], "h2": [LEVEL_H2, "upper"], "cells": [LEVEL_CELL, "two"],
                   "failures": [LEVEL_FAIL, "clopper_pearson"]},
        "representatives": dict(representatives), "failures": rep_failures, "contrasts": summary_contrasts,
        "iae": iae, "h2": h2, "sensitivity": {"seed": seeds[1], "max_bound_change": max_bound_change},
        "cross": cross_summary, "orders": orders, "headline": _headline(summary_contrasts, h2),
    }
    return {"contrasts": contrasts, "failures": failures, "secondary": secondary, "restarts": restarts,
            "cross": cross, "summary": summary}


def _headline(contrasts, h2) -> str:
    parts = []
    for name in CO_PRIMARY:
        e = contrasts[name]
        text = f"{name.split('_')[0]} vs pid: rho {e['rho']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}], {e['key']}"
        parts.append(text + (f" ({e['qualifier']})" if e["qualifier"] else ""))
    parts.append(f"H2 {'supported' if h2['supported'] else 'not supported'} (upper {h2['upper']:.4f})")
    return "; ".join(parts)


# --- Output ------------------------------------------------------------------------------------------


def _cell(value) -> str:
    """A CSV cell: None → empty, a flag → 0/1, an int as is, a float as repr (nan → 'nan')."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return repr(float(value))
    return str(value)


def _plain(value):
    """`value` with numpy scalars as Python ones and every non-finite float as None (strict JSON)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_tables(results, out_dir) -> list[Path]:
    """Write every table of `results` as <name>.csv and its summary, if any, as summary.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, columns in _TABLE_COLUMNS.items():
        if name not in results:
            continue
        path = out_dir / f"{name}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows([_cell(row[c]) for c in columns] for row in results[name])
        written.append(path)
    if "summary" in results:
        path = out_dir / "summary.json"
        path.write_text(json.dumps(_plain(results["summary"]), indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        written.append(path)
    return written


def compare_tables(written, stored_dir) -> list[str]:
    """One line per written CSV: identical to the stored one, or how many lines differ."""
    lines = []
    for path in written:
        stored = Path(stored_dir) / path.name
        if path.suffix != ".csv":
            continue
        if not stored.is_file():
            lines.append(f"{path.as_posix()}: no stored table {stored.as_posix()}")
            continue
        a, b = path.read_bytes(), stored.read_bytes()
        if a == b:
            lines.append(f"{path.as_posix()}: identical to {stored.as_posix()} ({len(a)} bytes)")
        else:
            la, lb = a.splitlines(), b.splitlines()
            differ = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
            lines.append(f"{path.as_posix()}: DIFFERS from {stored.as_posix()} in {differ} of {max(len(la), len(lb))} lines")
    return lines


# --- Inputs ------------------------------------------------------------------------------------------


def final_inputs(frozen_dir=FROZEN_DIR) -> SimpleNamespace:
    """Every input but the table: the test set, the frozen sets with their f and J on the tuning set,
    the representatives, lambda_V, V_ref and T_h. Nothing is typed here."""
    from src.scenarios.manifest import TEST_SET, load_listed_manifest
    from src.tuning.tuning import load_frozen_dir, load_inputs

    inputs = load_inputs()
    manifest = load_listed_manifest(TEST_SET)
    frozen = load_frozen_dir(frozen_dir)
    representatives = dict(frozen["representatives"])
    t_restarts = {(arm, seed): {"f": float(held.tuning["f"]), "J": float(held.tuning["J"])}
                  for arm in ARMS for seed, held in frozen["sets"][arm].items()}
    return SimpleNamespace(scenarios=manifest.scenarios, sets={key: key[1] == representatives[key[0]] for key in t_restarts},
                           representatives=representatives, t_restarts=t_restarts, lambda_V=inputs.cost.lambda_V,
                           V_ref=inputs.cost.V_ref, T_h=inputs.loop_cfg.T_h)


def table_inputs(rows) -> SimpleNamespace:
    """The scenarios, sets and representatives a run table itself names (for --ratios-only).

    The scenarios are the ids of the table's first parameter set, in the table's order, with each
    row's cell and scenario seed; a set is representative if its rows say so. TableError unless
    every arm has exactly one representative set.
    """
    if not rows:
        raise TableError("the table has no rows")
    first = (rows[0]["arm"], rows[0]["seed"])
    scenarios = [SimpleNamespace(id=row["id"], cell=row["cell"], seed=_int(row["scenario_seed"], "scenario_seed"))
                 for row in rows if (row["arm"], row["seed"]) == first]
    sets = {}
    for row in rows:
        sets.setdefault((row["arm"], _int(row["seed"], "seed")), _flag(row["representative"], "representative"))
    representatives = {}
    for (arm, seed), flag in sets.items():
        if flag:
            if arm in representatives:
                raise TableError(f"{arm}: two representative sets ({representatives[arm]} and {seed})")
            representatives[arm] = seed
    if set(representatives) != set(ARMS):
        raise TableError(f"expected one representative set for each of {ARMS}, got {sorted(representatives)}")
    return SimpleNamespace(scenarios=scenarios, sets=sets, representatives=representatives)


def ratios_only(rows, *, B=RESAMPLES, seeds=(BOOT_SEED, BOOT_SEED_ALT)) -> dict:
    """{"contrasts": rows} for a run table alone: its own representatives, cells and pairing."""
    inp = table_inputs(rows)
    data = table_arrays(rows, inp.scenarios, inp.sets)
    _, cell_index, scopes = _cells(inp.scenarios)
    rep = _representatives(data, inp.representatives)
    tables = {seed: stratified_indices(cell_index, B=B, seed=seed) for seed in seeds}
    return {"contrasts": contrast_rows(data, cell_index, scopes, rep, tables, seeds)}


def _f(x, digits=4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def report_lines(results) -> list[str]:
    """At most a dozen lines: failures first, then the pooled ratios with their intervals."""
    lines = []
    pooled = [row for row in results["contrasts"] if row["scope"] == "pooled" and row["metric"] == "itae"]
    summary = results.get("summary")
    if summary:
        fails = ", ".join(f"{arm} {entry['k']}/{entry['n']}" for arm, entry in summary["failures"].items())
        lines.append(f"failed runs of the representatives: {fails}")
    for row in pooled:
        a, b = row["contrast"].split("_")
        interval = f"upper {_f(row['hi'])}" if row["sides"] == "upper" else f"[{_f(row['lo'])}, {_f(row['hi'])}]"
        lines.append(f"rho({a}, {b}) = {_f(row['rho'])}, {100 * row['level']:g}% {interval}, n = {row['n']}, "
                     f"failures {row['n_fail_a']} and {row['n_fail_b']}")
    if summary:
        for name, entry in summary["contrasts"].items():
            lines.append(f"{name}: direction {entry['direction']}, size {entry['size']}"
                         + (f" ({entry['qualifier']})" if entry["qualifier"] else ""))
        lines.append(f"H2 (TSK not worse than Mamdani by more than {100 * summary['delta']:g}%): "
                     + ("supported" if summary["h2"]["supported"] else "not supported"))
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default=TABLE, help="the run table to read")
    parser.add_argument("--out", required=True, help="the folder for the tables")
    parser.add_argument("--ratios-only", action="store_true", help="only contrasts.csv, from the table alone")
    parser.add_argument("--compare", action="store_true", help="compare each table with the stored one under results/")
    args = parser.parse_args(argv)
    try:
        rows = read_table(args.table)
        if args.ratios_only:
            results = ratios_only(rows)
        else:
            inp = final_inputs()
            data = table_arrays(rows, inp.scenarios, inp.sets)
            results = analyse(data, inp.scenarios, representatives=inp.representatives, t_restarts=inp.t_restarts,
                              lambda_V=inp.lambda_V, V_ref=inp.V_ref, T_h=inp.T_h)
    except (OSError, ValueError) as exc:
        print(f"STOP: {exc}")
        return 1
    written = write_tables(results, args.out)
    lines = report_lines(results)
    lines += compare_tables(written, STORED[args.ratios_only]) if args.compare else [f"written: {p.as_posix()}" for p in written]
    print("\n".join(lines[:MAX_LINES + 6]))
    return 1 if any("DIFFERS" in line or "no stored table" in line for line in lines) else 0


if __name__ == "__main__":
    sys.exit(main())
