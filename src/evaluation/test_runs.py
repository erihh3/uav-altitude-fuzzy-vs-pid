"""The test runs: every frozen parameter set on a scenario set, with the reference model and the two
weight feedforward terms, and the run table.

`evaluate` builds the gust, noise and reference arrays once, then runs every controller on those same
arrays (paired runs) and returns the run table: one row per (controller, restart, scenario).

- **configs/feedforward.yaml** holds the reference model's w [rad/s] and the range of the told
  payload weight; **configs/scenarios/payload_told.yaml** holds, per scenario with a payload release,
  how wrong the told payload weight is (told ÷ true), drawn once.
- **Definitions.** Overshoot and settling time per reference step, within the step's segment (to
  that scenario's next event or the horizon); e_drop the peak error over [t_drop, t_drop + 5 s];
  t_rec the recovery time from the release to the horizon and t_rec20 the same rule to
  t_drop + 5 s; U_rms and the share of saturated steps. Empty means not applicable (no failure, no
  release); nan means not observed. Every quantity is measured against the raw reference r.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.evaluation.metrics import (peak_error, recovery_time, rms_thrust_deviation, saturation_share,
                                    settling_time, step_overshoot)
from src.io.hashing import read_sums, sha256_bytes
from src.scenarios.manifest import SCENARIO_DIR, SUMS, ManifestError
from src.sim.feedforward import TERM_NAMES, FeedforwardTerms, with_feedforward
from src.sim.run import run_batch
from src.tuning.harness import HarnessError
from src.tuning.tuning import build_groups, groups_fingerprint

FEEDFORWARD_YAML = "configs/feedforward.yaml"
TOLD_PATH = f"{SCENARIO_DIR}/payload_told.yaml"
COLUMNS = ("arm", "seed", "representative", "id", "cell", "scenario_seed", "failed", "t_fail", "itae", "iae", "V",
           "U_rms", "sat_pct", "Mp_1", "Mp_2", "ts_1", "ts_2", "e_drop", "t_rec", "t_rec20")
DROP_WINDOW = 5.0  # s: e_drop's window and t_rec20's
_FEEDFORWARD_KEYS = {"version", "terms", "smooth", "drop"}
_FEEDFORWARD_VERSION = "feedforward_1"


# --- Settings -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedforwardSpec:
    """configs/feedforward.yaml: the smooth target's w [rad/s] and the told-weight range, the same for every arm."""

    w: float
    factor_low: float
    factor_high: float
    sha256: str

    def terms(self, on, m0) -> FeedforwardTerms:
        """The `FeedforwardTerms` object with the terms of `on` switched on (a tuple of names)."""
        return FeedforwardTerms(on=tuple(on), w=self.w, m0=float(m0))


def _number(value, where) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def load_feedforward(path=FEEDFORWARD_YAML) -> FeedforwardSpec:
    """Read configs/feedforward.yaml; ValueError on a key or value the code doesn't implement."""
    data = Path(path).read_bytes()
    doc = yaml.safe_load(data)
    if not isinstance(doc, Mapping) or set(doc) != _FEEDFORWARD_KEYS or doc["version"] != _FEEDFORWARD_VERSION:
        raise ValueError(f"{path}: expected version {_FEEDFORWARD_VERSION} with exactly the keys {sorted(_FEEDFORWARD_KEYS)}")
    if tuple(doc["terms"]) != TERM_NAMES:
        raise ValueError(f"{path}: terms: expected {list(TERM_NAMES)}, got {doc['terms']!r}")
    smooth, drop = doc["smooth"], doc["drop"]
    if set(smooth) != {"order", "w"} or smooth["order"] != 3 or set(drop) != {"factor_low", "factor_high"}:
        raise ValueError(f"{path}: smooth needs order 3 and w; drop needs factor_low and factor_high")
    w = _number(smooth["w"], "smooth.w")
    low, high = _number(drop["factor_low"], "drop.factor_low"), _number(drop["factor_high"], "drop.factor_high")
    if not w > 0.0 or not 0.0 < low < high:
        raise ValueError(f"{path}: expected w > 0 and 0 < factor_low < factor_high")
    return FeedforwardSpec(w=w, factor_low=low, factor_high=high, sha256=sha256_bytes(data))


def _listed(path, sums_path) -> bytes:
    """The bytes of a file of configs/scenarios/, refused unless their hash is the one the sums file lists."""
    data = Path(path).read_bytes()
    rel = f"{SCENARIO_DIR}/{Path(path).name}"
    listed = read_sums(sums_path).get(rel)
    if listed != sha256_bytes(data):
        raise ManifestError(f"{path}: its sha256 is not the one {sums_path} lists for {rel} ({listed})")
    return data


def load_told(path=TOLD_PATH, *, sums_path=SUMS) -> dict[str, float]:
    """{scenario id: told weight ÷ true weight} of the scenarios with a payload release."""
    doc = yaml.safe_load(_listed(path, sums_path))
    if not isinstance(doc, Mapping) or set(doc) != {"rule", "factors"}:
        raise ManifestError(f"{path}: expected the keys rule and factors")
    return {str(k): _number(v, f"factors.{k}") for k, v in doc["factors"].items()}


# --- The feedforward arrays and the runs ----------------------------------------------------------------


def feedforward_arrays(scenarios, told, plant, loop_cfg) -> tuple[np.ndarray, np.ndarray]:
    """(hover (S,), drops (S, K)) in N, for the scenarios in their order; no arm argument, by design.

    hover = (m_before − m0)·g. drops = 0 before the release sample and −factor·(m_before − m_after)·g
    from it on; the release sample is round(t_drop/T_s), the sample at which the plant's mass changes.
    HarnessError if a scenario with a release has no told factor, or if r0 is not 0.
    """
    K = loop_cfg.K
    hover = np.empty(len(scenarios))
    drops = np.zeros((len(scenarios), K))
    for i, s in enumerate(scenarios):
        if s.r0 != 0.0:
            raise HarnessError(f"{s.id}: r0 = {s.r0} m; the smooth target needs a reference that starts at 0 m")
        hover[i] = (s.m_before - plant.m0) * plant.g
        if s.t_drop is None:
            continue
        if s.id not in told:
            raise HarnessError(f"{s.id}: a drop scenario without a told payload factor")
        k_drop = int(round(s.t_drop / loop_cfg.T_s))
        drops[i, k_drop:] = -told[s.id] * (s.m_before - s.m_after) * plant.g
    return hover, drops


def _r(value) -> str:
    return repr(float(value))


def _time(value) -> str:
    return repr(round(float(value), 6))


def metrics_rows(batch, group, *, seeds, rep_seed, plant, loop_cfg, fail_threshold) -> list:
    """The C·S rows of the run table for one batch, restart-major.

    `group` is the batch's `DelayGroup`; seeds are the C restart seeds in candidate order and
    rep_seed the arm's representative among them. Every scenario is scored with its own events.
    HarnessError if the scenarios aren't the batch's, if one doesn't have two steps, if a drop isn't
    its last event, or if a step's levels aren't the ones in the reference array.
    """
    C, S = batch.failed.shape
    scenarios = list(group.scenarios)
    seeds = [int(seed) for seed in seeds]
    ids = tuple(sc.id for sc in scenarios)
    if len(seeds) != C or rep_seed not in seeds or ids != tuple(batch.ids) or ids != tuple(group.exo.ids):
        raise HarnessError(f"{batch.arm}: {C} candidates for the seeds {seeds} (representative {rep_seed}); "
                           f"{len(scenarios)} scenarios for the batch's {S} ids")
    h, n_sub, T_s = loop_cfg.h, loop_cfg.n_sub, loop_cfg.T_s
    N = batch.z.shape[-1]
    t = np.arange(N) * h  # (N,)
    horizon = N * h
    r = np.asarray(group.exo.r, dtype=np.float64)  # (S, K)
    if r.shape != (S, N // n_sub) or abs(horizon - loop_cfg.T_h) > 1e-9:
        raise HarnessError(f"{batch.arm}: reference of shape {r.shape} and {N} substeps; expected "
                           f"{(S, loop_cfg.K)} and {loop_cfg.N}")
    U_rms = rms_thrust_deviation(batch.T_c, plant.feedforward, batch.k_end)  # (C, S)
    sat = saturation_share(batch.pre_sat, plant.T_min, plant.T_max, batch.k_end)  # (C, S)

    per_scenario = []
    for s, sc in enumerate(scenarios):
        steps, events = tuple(sc.steps), tuple(float(e) for e in sc.events)
        if len(steps) != 2:
            raise HarnessError(f"{sc.id}: {len(steps)} reference steps; the table has columns for two")
        z, i_fail = batch.z[:, s], batch.i_fail[:, s]  # (C, N), (C,)
        r_sub = np.repeat(r[s], n_sub)  # (N,)
        cols = {}
        level = float(sc.r0)
        for j, (t_j, dr) in enumerate(steps, start=1):
            k_j = int(round(t_j / T_s))
            if abs(r[s, k_j - 1] - level) > 1e-12 or abs(r[s, k_j] - (level + dr)) > 1e-12:
                raise HarnessError(f"{sc.id}: step {j} at {t_j} s goes {level} -> {level + dr} m; the reference "
                                   f"array holds {r[s, k_j - 1]} -> {r[s, k_j]} m")
            later = [e for e in events if e > t_j]
            t_next = min(later) if later else horizon
            cols[f"Mp_{j}"] = step_overshoot(t, z, level, level + dr, t_j, t_next, i_fail=i_fail)
            cols[f"ts_{j}"] = settling_time(t, z, level, level + dr, t_j, t_next, i_fail=i_fail, e_fail=fail_threshold)
            level += dr
        if sc.t_drop is not None:
            t_drop = float(sc.t_drop)
            if t_drop not in events or any(e > t_drop for e in events):
                raise HarnessError(f"{sc.id}: the drop at {t_drop} s is not the last of the events {events}")
            t_window = min(t_drop + DROP_WINDOW, horizon)
            cols["e_drop"] = peak_error(t, r_sub, z, t_drop, t_window, i_fail=i_fail, e_fail=fail_threshold)
            cols["t_rec"] = recovery_time(t, r_sub, z, t_drop, horizon, i_fail=i_fail, e_fail=fail_threshold)
            cols["t_rec20"] = recovery_time(t, r_sub, z, t_drop, t_window, i_fail=i_fail, e_fail=fail_threshold)
        per_scenario.append(cols)

    rows = []
    for c in range(C):
        for s, sc in enumerate(scenarios):
            cols = per_scenario[s]
            failed = bool(batch.failed[c, s])
            drop = sc.t_drop is not None
            head = [batch.arm, str(seeds[c]), str(int(seeds[c] == rep_seed)), str(sc.id), str(sc.cell)]
            rows.append(head + [
                str(int(sc.seed)), str(int(failed)), _time(batch.t_sim[c, s]) if failed else "",
                _r(batch.itae[c, s]), _r(batch.iae[c, s]), _r(batch.V[c, s]), _r(U_rms[c, s]), _r(sat[c, s]),
                _r(cols["Mp_1"][c]), _r(cols["Mp_2"][c]), _time(cols["ts_1"][c]), _time(cols["ts_2"][c]),
                _r(cols["e_drop"][c]) if drop else "", _time(cols["t_rec"][c]) if drop else "",
                _time(cols["t_rec20"][c]) if drop else ""])
    return rows


def evaluate(arms, thetas, seeds, rep_seeds, manifest, plant, loop_cfg, *, spec, told, fail_threshold,
             on=TERM_NAMES, on_batch=None) -> dict:
    """Run every arm and parameter set on one scenario set, on the same arrays for all of them.

    arms is {name: Arm} in the order to run; thetas {name: (C, n)} each arm's C parameter sets in
    its parameter order; seeds {name: the C restart seeds}; rep_seeds {name: its representative}.
    spec is `load_feedforward`'s result and told `load_told`'s; `on` names the terms that are on
    (all three by default; () is the plain loop). HarnessError unless every batch ran on its group's
    arrays and the arrays are unchanged afterwards. `on_batch(name, group, batch)` may reduce a
    batch before it is dropped.

    Returns {"rows" (a list of string lists, ordered by arm, restart and manifest index),
    "fingerprint", "group_fingerprints", "lanes", "batches", "failed", "scenarios",
    "manifest_sha256"}.
    """
    groups = build_groups(manifest, plant, loop_cfg)
    before = {repr(group.d): group.exo.fingerprint() for group in groups}
    arrays_of = {repr(group.d): feedforward_arrays(group.scenarios, told, plant, loop_cfg) for group in groups}
    position = {s.id: i for i, s in enumerate(manifest.scenarios)}
    terms = spec.terms(on, plant.m0)
    rows = []
    lanes = batches = failed = 0
    for name, arm in arms.items():
        theta = np.asarray(thetas[name], dtype=np.float64)
        if theta.ndim != 2 or theta.shape[1] != len(arm.param_names):
            raise HarnessError(f"{name}: thetas of shape {theta.shape}; the arm has {arm.param_names}")
        params = {q: theta[:, i] for i, q in enumerate(arm.param_names)}
        arm_rows = []
        for group in groups:
            key_d = repr(group.d)
            batch = run_batch(with_feedforward(arm, terms, *arrays_of[key_d]), params, group.exo, plant, loop_cfg,
                              fail_threshold=fail_threshold)
            if batch.exo_fingerprint != before[key_d]:
                raise HarnessError(f"{name}, d = {group.d}: the batch ran on other arrays")
            got_rows = metrics_rows(batch, group, seeds=seeds[name], rep_seed=rep_seeds[name],
                                    plant=plant, loop_cfg=loop_cfg, fail_threshold=fail_threshold)
            if on_batch is not None:
                on_batch(name, group, batch)
            arm_rows += got_rows
            lanes += batch.failed.size
            failed += int(batch.failed.sum())
            batches += 1
            del batch
        order = {int(seed): i for i, seed in enumerate(seeds[name])}

        def key(row, order=order):
            return (order[int(row[1])], position[row[3]])

        rows += sorted(arm_rows, key=key)
    after = {repr(group.d): group.exo.fingerprint() for group in groups}
    if after != before:
        raise HarnessError("the gust, noise or reference arrays changed during the runs")
    return {"rows": rows, "fingerprint": groups_fingerprint(groups), "group_fingerprints": before, "lanes": lanes,
            "batches": batches, "failed": failed, "scenarios": len(manifest.scenarios),
            "manifest_sha256": manifest.file_sha256}


def csv_bytes(columns, rows) -> bytes:
    """A table as UTF-8 CSV bytes with \\n line ends; HarnessError on a row of the wrong width."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for n, row in enumerate(rows):
        if len(row) != len(columns):
            raise HarnessError(f"table: row {n} has {len(row)} columns; expected {len(columns)}")
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def write_table(rows, path) -> int:
    """Write the run table to `path`, once; return the number of rows.

    A file that exists raises FileExistsError: a run table is never overwritten.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(csv_bytes(COLUMNS, rows))
    return len(rows)
