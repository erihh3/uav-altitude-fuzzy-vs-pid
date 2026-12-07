"""Tuning: delay groups, the objective with its phase-margin term, one restart as a job, the pool and the freeze.

- **Delay groups.** The tuning set mixes delays and the array builder takes one delay per call, so a
  set is split by delay, one array set per group, one lockstep batch per group and candidate
  generation.
- **Objective.** f = J + P + fail_penalty·n_fail. J is the mean of ln ITAE + λ_V·V/V_ref over all
  scenarios of all groups, n_fail the failed scenarios, P the margin term.
- **Margin term.** P = weight·min(max(0, target − PM_min), target − floor)/target. PM_min is the
  smallest linear phase margin (src/evaluation/margins.py) over the tuning set's own (mass, delay)
  pairs, taken from the set that is being tuned on and from nowhere else, so the test set's masses
  and delay cannot enter. The same term for every controller; a fuzzy controller enters through its
  small-signal PID gains. 0 ≤ P ≤ weight·(target − floor)/target (35) and J ≤ 14.63, so J + P < 50;
  `score_theta` asserts −50 < J + P < 50 for every candidate, so the spread stays below fail_penalty
  (100) and a candidate with a failed scenario always ranks below one without.
- **Jobs.** One restart of one controller per spawned process (pycma seeds numpy's global
  generator). A restart is never run twice into one folder.
- **Freeze.** Each restart's best counted candidate goes to `<frozen_dir>/<arm>_<seed>.yaml`. Its
  `tuning_sha256` holds the hash of configs/tuning.yaml, `manifest_sha256` the tuning set's, and
  `exo_fingerprint` one hash over the delay groups' fingerprints in delay order. `tuning.J` is
  J + P, so f = J + 100·n_fail.
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing
import os
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cma
import numpy as np
import yaml

from src.evaluation.margins import phase_margin_min, pid_equivalent_batch
from src.io.config import frozen_text, load_cost_spec, load_frozen, load_loop_config, load_tuning_spec
from src.io.hashing import append_sums, read_sums, sha256_bytes, sha256_file
from src.plant.dynamics import load_plant
from src.scenarios.manifest import PATHS, TUNING_SET, delay_groups, load_listed_manifest
from src.scenarios.streams import build_exogenous
from src.sim.run import check_equal_treatment, load_arm, run_batch
from src.tuning.cost import CostError, decode, objective_values
from src.tuning.harness import HarnessError, load_restart, population_size, run_restart, save_restart

TUNING_YAML = "configs/tuning.yaml"
ARMS = ("pid", "mamdani", "tsk")
RESTARTS_DIR = "restarts"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_READS = ("plant", "loop", "pid", "mamdani", "tsk")


# --- configs/tuning.yaml: the margin term and the files it names ----------------------------------------


@dataclass(frozen=True)
class MarginTerm:
    """The cost's margin term: P = weight·min(max(0, target − PM_min), target − floor)/target (degrees)."""

    target_deg: float
    weight: float
    floor_deg: float

    @property
    def bound(self) -> float:
        """The largest value P can take."""
        return self.weight * (self.target_deg - self.floor_deg) / self.target_deg

    def penalty(self, pm_min) -> np.ndarray:
        """P for PM_min (C,) in degrees; −inf (no crossover) counts as the floor."""
        pm = np.maximum(np.asarray(pm_min, dtype=np.float64), self.floor_deg)
        shortfall = np.clip(self.target_deg - pm, 0.0, self.target_deg - self.floor_deg)
        return self.weight * shortfall / self.target_deg


@dataclass(frozen=True)
class Setup:
    """The `reads` and `margin_term` sections of configs/tuning.yaml. reads is {name: (path, sha256)}."""

    reads: dict
    margin: MarginTerm
    sha256: str


def _keys(body, expected, where):
    if not isinstance(body, Mapping) or set(body) != set(expected):
        found = sorted(body) if isinstance(body, Mapping) else body
        raise ValueError(f"{where}: expected exactly the keys {sorted(expected)}, got {found!r}")
    return body


def _num(value, where, *, positive=False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    if positive and not value > 0:
        raise ValueError(f"{where}: expected a value > 0, got {value!r}")
    return float(value)


def load_setup(path=TUNING_YAML) -> Setup:
    """Read and validate the `reads` and `margin_term` sections; ValueError naming the key on any violation.

    Checked: the five files of `reads` with full hashes; the margin term (target > 0, weight > 0,
    floor < target, pairs = tuning_set_mass_delay_pairs). The other sections are checked by
    src/io/config.py's loaders.
    """
    data = Path(path).read_bytes()
    doc = yaml.safe_load(data)
    where = Path(path).name
    if not isinstance(doc, Mapping) or "reads" not in doc or "margin_term" not in doc:
        raise ValueError(f"{where}: expected the sections reads and margin_term")
    reads = {}
    for name, entry in _keys(doc["reads"], _READS, f"{where}: reads").items():
        _keys(entry, {"path", "sha256"}, f"{where}: reads.{name}")
        digest = entry["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{where}: reads.{name}.sha256: expected a full lower-case sha256, got {digest!r}")
        reads[name] = (str(entry["path"]), digest)
    term = doc["margin_term"]
    at = f"{where}: margin_term"
    _keys(term, {"target_deg", "weight", "floor_deg", "pairs"}, at)
    if term["pairs"] != "tuning_set_mass_delay_pairs":
        raise ValueError(f"{at}.pairs: only tuning_set_mass_delay_pairs is implemented, got {term['pairs']!r}")
    target, weight = _num(term["target_deg"], f"{at}.target_deg", positive=True), _num(term["weight"], f"{at}.weight", positive=True)
    floor = _num(term["floor_deg"], f"{at}.floor_deg")
    if not floor < target:
        raise ValueError(f"{at}.floor_deg: expected a value below target_deg, got {floor!r}")
    return Setup(reads=reads, margin=MarginTerm(target, weight, floor), sha256=sha256_bytes(data))


@dataclass(frozen=True, eq=False)
class Inputs:
    """What every run reads, loaded once: the setup, the plant, the loop, the cost, the optimiser
    settings, the three arms, and {path: sha256} of the files they came from."""

    setup: Setup
    plant: object
    loop_cfg: object
    cost: object
    tuning: object
    arms: dict
    sums: dict


def load_inputs(path=TUNING_YAML) -> Inputs:
    """Load the tuning file and the files it names, each checked against the hash the file holds.

    HarnessError if a file's bytes differ from the listed hash or if the loaders read other bytes;
    ValueError if the arms' boxes break equal treatment (`check_equal_treatment`).
    """
    setup = load_setup(path)
    sums = {str(path): setup.sha256}
    for name, (file_path, digest) in setup.reads.items():
        found = sha256_file(file_path)
        if found != digest:
            raise HarnessError(f"{file_path}: sha256 {found} differs from the one {path} holds ({digest})")
        sums[file_path] = digest
    plant = load_plant(setup.reads["plant"][0])
    loop_cfg = load_loop_config(setup.reads["loop"][0])
    cost = load_cost_spec(path)
    tuning = load_tuning_spec(path)
    arms = {name: load_arm(name, str(Path(setup.reads[name][0]).parent)) for name in ARMS}
    loaded = {setup.reads["loop"][0]: loop_cfg.sha256, str(path): tuning.sha256,
              **{setup.reads[name][0]: arm.source_sha256 for name, arm in arms.items()}}
    for file_path, digest in loaded.items():
        if digest != sums[file_path] or cost.sha256 != tuning.sha256:
            raise HarnessError(f"{file_path}: the bytes loaded differ from the hashed ones")
    check_equal_treatment(arms.values())
    return Inputs(setup=setup, plant=plant, loop_cfg=loop_cfg, cost=cost, tuning=tuning, arms=arms, sums=sums)


# --- Delay groups -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DelayGroup:
    """The scenarios of one delay: d [s], their `Scenario` objects in manifest order, and their arrays."""

    d: float
    scenarios: tuple
    exo: object

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(s.id for s in self.scenarios)


def build_groups(manifest, plant, loop_cfg) -> tuple[DelayGroup, ...]:
    """One `DelayGroup` per delay of `manifest`, in ascending delay; arrays built once, before any arm.

    The only path from a scenario set to its arrays.
    """
    return tuple(DelayGroup(d=d, scenarios=sub.scenarios,
                            exo=build_exogenous(sub, plant, T_s=loop_cfg.T_s, h=loop_cfg.h, T_h=loop_cfg.T_h))
                 for d, sub in delay_groups(manifest))


def groups_fingerprint(groups) -> str:
    """One SHA-256 over the groups' array fingerprints, in delay order: 'n_d:fingerprint' lines."""
    lines = [f"{int(group.exo.n_d)}:{group.exo.fingerprint()}" for group in groups]
    return sha256_bytes("\n".join(lines).encode("ascii"))


def mass_delay_pairs(groups) -> tuple[tuple[float, float], ...]:
    """The distinct (mass [kg], delay [s]) pairs of the groups' scenarios, sorted; a drop run gives two."""
    pairs = set()
    for group in groups:
        for s in group.scenarios:
            pairs.add((float(s.m_before), float(group.d)))
            if s.m_after is not None:
                pairs.add((float(s.m_after), float(group.d)))
    return tuple(sorted(pairs))


# --- Objective ----------------------------------------------------------------------------------------


def _frozen(value, dtype=np.float64) -> np.ndarray:
    a = np.array(value, dtype=dtype, order="C", copy=True)
    a.setflags(write=False)
    return a


def margin_values(arm_name, theta, pairs, plant, loop_cfg) -> np.ndarray:
    """PM_min [deg] (C,) of the parameter sets θ (C, n) over `pairs`; −inf where a pair has no crossover."""
    gains = pid_equivalent_batch(arm_name, theta)
    return phase_margin_min(gains, pairs, T_s=loop_cfg.T_s, tau_T=plant.tau_T)


def score_theta(arm, theta, groups, plant, loop_cfg, cost, margin, *, on_batch=None) -> dict:
    """Run C parameter sets θ (C, n) of one arm on every delay group and score them.

    Returns {"J_plain", "penalty", "J", "f" (C,) float64, "n_fail" (C,) int64, "pm_min" (C,) or
    None, "itae", "V", "failed" (C, S) in group order, "ids"}. J_plain is the cost J over all S
    scenarios of all groups; penalty is the margin term (zeros when `margin` is None); J = J_plain
    + penalty; f = J + fail_penalty·n_fail. `on_batch(group, batch)` sees each batch before it is
    dropped. CostError if a J is non-finite or ≤ J_floor (`objective_values`), or if J + P leaves
    (−fail_penalty/2, fail_penalty/2), which could break failure dominance.
    """
    theta = np.asarray(theta, dtype=np.float64)
    n = len(arm.param_names)
    if theta.ndim != 2 or theta.shape[0] < 1 or theta.shape[1] != n:
        raise ValueError(f"theta: expected shape (C, {n}) with C >= 1, got {theta.shape}")
    if not groups:
        raise ValueError("groups: expected at least one delay group")
    params = {name: theta[:, i] for i, name in enumerate(arm.param_names)}
    itae, V, failed, ids = [], [], [], []
    for group in groups:
        if abs(float(group.exo.T_h) - float(loop_cfg.T_h)) > 1e-9:
            raise ValueError(f"group d = {group.d}: its horizon {group.exo.T_h} s differs from the loop's {loop_cfg.T_h} s")
        batch = run_batch(arm, params, group.exo, plant, loop_cfg, fail_threshold=cost.error_threshold)
        if on_batch is not None:
            on_batch(group, batch)
        itae.append(batch.itae)
        V.append(batch.V)
        failed.append(batch.failed)
        ids.extend(batch.ids)
        del batch
    itae, V, failed = (np.concatenate(parts, axis=1) for parts in (itae, V, failed))  # (C, S)
    J_plain, n_fail, _ = objective_values(itae, V, failed, cost)  # CostError on a bad J
    if margin is None:
        pm_min, penalty = None, np.zeros(theta.shape[0])
    else:
        pm_min = margin_values(arm.name, theta, mass_delay_pairs(groups), plant, loop_cfg)
        penalty = margin.penalty(pm_min)
    J = J_plain + penalty
    half = 0.5 * cost.fail_penalty  # −half < J + P < half, so any two candidates differ by less than fail_penalty
    if not np.all(np.isfinite(J) & (J > -half) & (J < half)):
        raise CostError(f"J + P = {J.tolist()}: expected finite values inside (−{half}, {half}), so that "
                        f"fail_penalty = {cost.fail_penalty} exceeds their spread (failure dominance)")
    return {"J_plain": J_plain, "penalty": penalty, "J": J, "f": J + cost.fail_penalty * n_fail,
            "n_fail": n_fail, "pm_min": pm_min, "itae": itae, "V": V, "failed": failed, "ids": tuple(ids)}


@dataclass(frozen=True, eq=False)
class TuningEvaluation:
    """One objective call: X and θ (C, n); f, J, J_plain, penalty (C,); n_fail (C,) int64."""

    X: np.ndarray
    theta: np.ndarray
    f: np.ndarray
    J: np.ndarray
    n_fail: np.ndarray
    J_plain: np.ndarray
    penalty: np.ndarray


class TuningObjective:
    """f(x) of one arm on the delay groups of one set, with the margin term (None for no term).

    The harness's contract (`run_restart`): a callable X (λ, n) -> an object with theta, f, J and
    n_fail, and an int `n_evals` that grows by λ on every call, before anything is simulated.
    """

    def __init__(self, arm, groups, plant, loop_cfg, cost, margin):
        self.arm, self.groups, self.plant, self.loop_cfg, self.cost, self.margin = arm, tuple(groups), plant, loop_cfg, cost, margin
        self.n_evals = 0

    def __call__(self, X) -> TuningEvaluation:
        X = _frozen(X)
        theta = _frozen(decode(X, self.arm.lower, self.arm.upper))
        self.n_evals += theta.shape[0]  # every candidate of every call counts
        s = score_theta(self.arm, theta, self.groups, self.plant, self.loop_cfg, self.cost, self.margin)
        return TuningEvaluation(X=X, theta=theta, f=_frozen(s["f"]), J=_frozen(s["J"]), n_fail=_frozen(s["n_fail"], np.int64),
                                J_plain=_frozen(s["J_plain"]), penalty=_frozen(s["penalty"]))


# --- Jobs ---------------------------------------------------------------------------------------------


def _job_path(run_dir, arm_name, seed) -> Path:
    return Path(run_dir) / RESTARTS_DIR / f"{arm_name}_{seed}.npz"


def tune_job(arm_name, seed, n_evals, run_dir, *, config_sums, check_only=False) -> dict:
    """One restart of one arm in the calling process; returns a small record (no arrays).

    config_sums is the parent's {path: sha256} of the tuning file, the five files it names and the
    tuning set's file; the job checks each on disk, then loads everything itself (`load_inputs`),
    reads the tuning set from its listed file only, builds the delay groups and runs `run_restart`
    for exactly n_evals counted evaluations with the margin term. The result goes to
    run_dir/restarts/<arm>_<seed>.npz with a .json record beside it. With `check_only` it stops
    before the first evaluation. HarnessError on a hash that differs and on a result that exists.
    """
    sums = {str(path): str(digest) for path, digest in dict(config_sums).items()}
    for path, digest in sums.items():
        found = sha256_file(path)
        if found != digest:
            raise HarnessError(f"{path}: sha256 {found} differs from the parent's {digest}")
    inputs = load_inputs(TUNING_YAML)
    missing = [path for path in (*inputs.sums, PATHS[TUNING_SET]) if path not in sums]
    if missing:
        raise HarnessError(f"config_sums: the parent's hashes lack {missing}")
    manifest = load_listed_manifest(TUNING_SET)
    if manifest.file_sha256 != sums[PATHS[TUNING_SET]]:
        raise HarnessError(f"{PATHS[TUNING_SET]}: the bytes loaded differ from the parent's hash")
    arm = inputs.arms[arm_name]
    groups = build_groups(manifest, inputs.plant, inputs.loop_cfg)
    margin = inputs.setup.margin
    objective = TuningObjective(arm, groups, inputs.plant, inputs.loop_cfg, inputs.cost, margin)
    n = len(arm.param_names)
    options = copy.deepcopy(dict(inputs.tuning.options))
    options["seed"] = seed
    scenarios = sum(len(group.scenarios) for group in groups)
    record = {
        "arm": arm_name, "seed": seed, "n": n, "lam": population_size(n), "n_evals": n_evals,
        "cma": cma.__version__, "numpy": np.__version__, "options": options,
        "fingerprint": groups_fingerprint(groups),
        "group_fingerprints": {repr(group.d): group.exo.fingerprint() for group in groups},
        "manifest_version": manifest.version, "manifest_sha256": manifest.file_sha256,
        "arm_sha256": arm.source_sha256, "tuning_sha256": inputs.setup.sha256, "config_sums": sums,
        "margin_pairs": [list(pair) for pair in mass_delay_pairs(groups)] if margin is not None else [],
        "bounds": {name: [float(lo), float(hi)] for name, lo, hi in zip(arm.param_names, arm.lower, arm.upper)},
        "process": multiprocessing.current_process().name,
        "threads": {var: os.environ.get(var) for var in THREAD_VARS},
        "scenarios": scenarios, "evaluations": objective.n_evals,
    }
    if check_only:
        return record
    path = _job_path(run_dir, arm_name, seed)
    if path.exists():
        raise HarnessError(f"{path} exists: a restart is never run twice into one folder")
    result = run_restart(objective, n, seed=seed, n_evals=n_evals, spec=inputs.tuning, label=arm_name)
    save_restart(result, path)
    best = result.theta_best[None, :]
    pm_best = None if margin is None else float(margin_values(arm_name, best, mass_delay_pairs(groups),
                                                               inputs.plant, inputs.loop_cfg)[0])
    penalty_best = 0.0 if margin is None else float(margin.penalty(np.array([pm_best]))[0])
    record.update({
        "evaluations": objective.n_evals, "rows": result.n_evals, "lanes": objective.n_evals * scenarios,
        "path": path.as_posix(), "param_names": list(arm.param_names),
        "i_best": result.i_best, "f_best": result.f_best, "J_best": result.J_best,
        "n_fail_best": result.n_fail_best, "penalty_best": penalty_best,
        "pm_min_best": pm_best if pm_best is None or np.isfinite(pm_best) else None,
        "x_best": result.x_best.tolist(), "theta_best": result.theta_best.tolist(),
        "first_stop_generation": None if result.first_stop is None else int(result.first_stop[0]),
        "bound_excess": result.bound_excess, "cpu_s": result.cpu_s, "wall_s": result.wall_s,
    })
    with open(path.with_suffix(".json"), "x", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1, allow_nan=False)
        fh.write("\n")
    return record


def _stored(path, arm_name, seed, n_evals, sums) -> dict:
    side = path.with_suffix(".json")
    if not side.is_file():
        raise HarnessError(f"{path} has no record beside it: the job was cut off; move both files away and resume")
    record = json.loads(side.read_text(encoding="utf-8"))
    result = load_restart(path)
    same = (record.get("arm") == arm_name == result.label and record.get("seed") == seed == result.seed
            and record.get("n_evals") == n_evals == result.n_evals == record.get("rows"))
    if not same or record.get("config_sums") != sums:
        raise HarnessError(f"{path}: holds another job, or ran with other config files, than this launch asks for")
    return {**record, "resumed": True}


def run_jobs(jobs, *, n_evals, cores, run_dir, config_sums, check_only=False, log) -> list[dict]:
    """Run each (arm, seed) of `jobs` as one `tune_job` in its own spawned process; return the records.

    A job whose .npz exists in run_dir/restarts/ is not run again; its stored record is checked and
    used. All jobs are waited for; then HarnessError if any failed. Asserted across the records: one
    array fingerprint, one package version, one options dict apart from the seed, each job's seed
    in its options, the objective's count equal to the rows logged and to n_evals, and a distinct
    process for each job run now. The caller sets the thread variables before this call.
    """
    jobs = [(str(arm_name), int(seed)) for arm_name, seed in jobs]
    if not jobs or len(set(jobs)) != len(jobs):
        raise HarnessError(f"jobs: expected distinct (arm, seed) pairs, got {jobs}")
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise HarnessError(f"cores: expected an integer >= 1, got {cores!r}")
    sums = {str(path): str(digest) for path, digest in dict(config_sums).items()}
    records, pending = {}, []
    for arm_name, seed in jobs:
        path = _job_path(run_dir, arm_name, seed)
        if not check_only and path.exists():
            records[(arm_name, seed)] = _stored(path, arm_name, seed, n_evals, sums)
            log(f"job {arm_name} seed {seed}: already in {path}, not run again")
        else:
            pending.append((arm_name, seed))
    failures = []
    if pending:
        if not check_only:
            (Path(run_dir) / RESTARTS_DIR).mkdir(parents=True, exist_ok=True)
        workers = min(cores, len(pending))
        log(f"pool: {len(pending)} jobs on {workers} spawned processes"
            + ("; check only" if check_only else f"; {n_evals} evaluations each"))
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, maxtasksperchild=1) as pool:
            handles = [(job, pool.apply_async(tune_job, (job[0], job[1], n_evals, str(run_dir)),
                                              {"config_sums": sums, "check_only": check_only}))
                       for job in pending]
            pool.close()
            for (arm_name, seed), handle in handles:
                try:
                    record = handle.get()
                except Exception as exc:  # logged; raised after the others end
                    failures.append((arm_name, seed, exc))
                    log(f"job {arm_name} seed {seed}: FAILED\n{''.join(traceback.format_exception(exc))}")
                    continue
                records[(arm_name, seed)] = record
                log(f"job {arm_name} seed {seed}: " + ("checked" if check_only else
                    f"best f {record['f_best']!r} at evaluation {record['i_best'] + 1}, cpu {record['cpu_s']:.1f} s"))
            pool.join()
    if failures:
        arm_name, seed, exc = failures[0]
        raise HarnessError(f"{len(failures)} of {len(pending)} jobs failed; the first is {arm_name} seed {seed}: "
                           f"{type(exc).__name__}: {exc}") from exc
    ordered = [records[job] for job in jobs]
    for key in ("fingerprint", "cma", "manifest_sha256", "tuning_sha256"):
        if len({record[key] for record in ordered}) != 1:
            raise HarnessError(f"the jobs disagree on {key}")
    shared = [{k: v for k, v in record["options"].items() if k != "seed"} for record in ordered]
    if any(options != shared[0] for options in shared):
        raise HarnessError("the jobs disagree on the options handed to pycma")
    for (arm_name, seed), record in zip(jobs, ordered):
        counts = (0,) if check_only else (record.get("rows"), n_evals)
        if record["options"].get("seed") != seed or any(record["evaluations"] != count for count in counts):
            raise HarnessError(f"job {arm_name} seed {seed}: wrong seed or evaluation count in its record")
    fresh = [records[job]["process"] for job in pending]
    if len(set(fresh)) != len(fresh):
        raise HarnessError(f"two jobs shared a process: {fresh}")
    return ordered


# --- Selection and freeze -----------------------------------------------------------------------------


def read_restarts(run_dir, arms, seeds) -> dict:
    """{arm: {seed: (RestartResult, record)}} of a finished tuning folder; HarnessError if one is missing."""
    out = {}
    for arm_name in arms:
        out[arm_name] = {}
        for seed in seeds:
            path = _job_path(run_dir, arm_name, seed)
            side = path.with_suffix(".json")
            if not path.is_file() or not side.is_file():
                raise HarnessError(f"{path}: the restart or its record is missing")
            result, record = load_restart(path), json.loads(side.read_text(encoding="utf-8"))
            if result.label != arm_name or result.seed != seed or record.get("arm") != arm_name:
                raise HarnessError(f"{path}: holds {result.label!r} seed {result.seed}")
            out[arm_name][seed] = (result, record)
    return out


def _finite(value, where) -> float:
    """`value` as a float if it is a finite real number (a bool is not); ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def select_representatives(final_f) -> dict:
    """Each arm's representative restart, {arm: seed}, in the order of `final_f`'s arms.

    final_f is {arm: {seed: f}}, each f a restart's final best f on the tuning set as the tuning
    recorded it. The representative is the seed with the lowest f; on a tie the lower seed wins.
    ValueError on an empty mapping, an arm without restarts, a seed that isn't a positive int (a
    seed read from JSON as text would put "9010" before "902") and an f that isn't a finite number.
    """
    if not isinstance(final_f, Mapping) or not final_f:
        raise ValueError(f"final_f: expected a non-empty {{arm: {{seed: f}}}} mapping, got {final_f!r}")
    chosen = {}
    for arm, by_seed in final_f.items():
        if not isinstance(by_seed, Mapping) or not by_seed:
            raise ValueError(f"final_f[{arm!r}]: expected a non-empty {{seed: f}} mapping, got {by_seed!r}")
        ranked = []
        for seed, f in by_seed.items():
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 1:
                raise ValueError(f"final_f[{arm!r}]: expected positive int seeds, got {seed!r}")
            ranked.append((_finite(f, f"final_f[{arm!r}][{seed}]"), seed))
        chosen[arm] = min(ranked)[1]  # the lowest f, then the lower seed
    return chosen


def selection(restarts) -> dict:
    """The representatives from the restart files: {"final_f": {arm: {seed: f}}, "representatives": {arm: seed}}."""
    final_f = {arm: {seed: float(result.f_best) for seed, (result, _) in by_seed.items()}
               for arm, by_seed in restarts.items()}
    return {"final_f": final_f, "representatives": select_representatives(final_f)}


def freeze(restarts, sel, inputs, *, frozen_dir, manifest_sha256) -> dict:
    """Write the frozen sets, `representatives.yaml` and `SHA256SUMS` into `frozen_dir`, once.

    One `<arm>_<seed>.yaml` per restart (module docstring), each read back with `load_frozen`.
    FileExistsError if `frozen_dir` already holds any file: nothing in it is ever overwritten.
    Returns {"files": {path: sha256}, "sums": path}.
    """
    frozen_dir = Path(frozen_dir)
    if frozen_dir.exists() and any(frozen_dir.iterdir()):
        raise FileExistsError(f"{frozen_dir} is not empty: a frozen folder is never overwritten")
    frozen_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for arm_name, by_seed in restarts.items():
        arm = inputs.arms[arm_name]
        for seed, (result, record) in by_seed.items():
            if record.get("manifest_sha256") != manifest_sha256 or record.get("tuning_sha256") != inputs.setup.sha256:
                raise HarnessError(f"{arm_name} seed {seed}: its record is of another scenario set or tuning file")
            names = arm.param_names
            text = frozen_text(
                arm=arm_name, restart_seed=seed,
                params={q: float(result.theta_best[i]) for i, q in enumerate(names)},
                x={q: float(result.x_best[i]) for i, q in enumerate(names)},
                bounds={q: (float(arm.lower[i]), float(arm.upper[i])) for i, q in enumerate(names)},
                tuning={"N": int(result.n_evals), "i_best": int(result.i_best),
                        "f": float(result.f_best), "J": float(result.J_best), "n_fail": int(result.n_fail_best)},
                provenance={"arm_sha256": arm.source_sha256, "loop_sha256": inputs.loop_cfg.sha256,
                            "plant_sha256": inputs.setup.reads["plant"][1], "tuning_sha256": inputs.setup.sha256,
                            "manifest_sha256": manifest_sha256, "exo_fingerprint": record["fingerprint"],
                            "cma": record["cma"], "numpy": record["numpy"]})
            path = frozen_dir / f"{arm_name}_{seed}.yaml"
            with open(path, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            load_frozen(path)  # reads back, or ValueError
            files[path.as_posix()] = sha256_file(path)
    lines = ["rule: 'per arm, the restart with the lowest final best f on the tuning set (f = J + P + 100*n_fail), "
             "read from the tuning restart files; ties go to the lower seed'",
             "representatives:"]
    lines += [f"  {arm}: {seed}" for arm, seed in sel["representatives"].items()]
    lines.append("final_best_f:")
    for arm, by_seed in sel["final_f"].items():
        lines.append(f"  {arm}:")
        lines += [f"    {seed}: {f!r}" for seed, f in by_seed.items()]
    rep_path = frozen_dir / "representatives.yaml"
    with open(rep_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    files[rep_path.as_posix()] = sha256_file(rep_path)
    sums_path = frozen_dir / "SHA256SUMS"
    append_sums(sums_path, list(files.items()))
    return {"files": files, "sums": sums_path.as_posix()}


def load_frozen_dir(frozen_dir, arms=ARMS) -> dict:
    """{"sets": {arm: {seed: FrozenSet}}, "representatives": {arm: seed}} of a frozen folder, every
    file checked against the folder's SHA256SUMS first (HarnessError otherwise)."""
    frozen_dir = Path(frozen_dir)
    sums = read_sums(frozen_dir / "SHA256SUMS")
    if not sums:
        raise HarnessError(f"{frozen_dir}: no SHA256SUMS; the folder is not a finished freeze")
    for path, digest in sums.items():
        if sha256_file(path) != digest:
            raise HarnessError(f"{path}: its bytes differ from {frozen_dir}/SHA256SUMS")
    doc = yaml.safe_load((frozen_dir / "representatives.yaml").read_text(encoding="utf-8"))
    sets = {arm: {} for arm in arms}
    for path in sums:
        if Path(path).name == "representatives.yaml":
            continue
        frozen = load_frozen(path)
        sets[frozen.arm][frozen.restart_seed] = frozen
    reps = {arm: int(doc["representatives"][arm]) for arm in arms}
    for arm in arms:
        if reps[arm] not in sets[arm]:
            raise HarnessError(f"{frozen_dir}: the representative of {arm} (seed {reps[arm]}) has no frozen file")
    return {"sets": sets, "representatives": reps}


def theta_of(frozen, arm) -> np.ndarray:
    """A frozen set's parameters as θ (1, n) in the arm's parameter order."""
    return np.array([[frozen.params[name] for name in arm.param_names]], dtype=np.float64)


def representative_sets(frozen, inputs) -> tuple[dict, dict]:
    """({arm: θ (1, n)}, {arm: seed}) of the representatives of a frozen folder (`load_frozen_dir`)."""
    thetas = {arm: theta_of(frozen["sets"][arm][frozen["representatives"][arm]], inputs.arms[arm]) for arm in ARMS}
    return thetas, dict(frozen["representatives"])


def all_sets(frozen, inputs) -> tuple[dict, dict]:
    """({arm: θ (R, n)}, {arm: [seeds]}) of every frozen set of a folder, seeds ascending."""
    thetas, seeds = {}, {}
    for arm in ARMS:
        seeds[arm] = sorted(frozen["sets"][arm])
        thetas[arm] = np.concatenate([theta_of(frozen["sets"][arm][seed], inputs.arms[arm]) for seed in seeds[arm]])
    return thetas, seeds
