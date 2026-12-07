"""Vectorised scenario runner: lockstep evaluation of a parameter set over a scenario set.

One batch holds C candidates × S scenarios as lanes of shape (C, S); every lane advances one control
step per loop iteration. Four rules hold throughout:

- The ITAE and IAE are computed per group of scenarios with identical event tuples, each with its
  own events, and with e_fail = the failure threshold. `events` is always one tuple per scenario.
- `run_batch` reshapes every parameter from (C,) to (C, 1) once, before `arm.build`, so a gain
  can only broadcast over the scenario axis. Nothing else reshapes.
- Every time is index·h: t = arange(N)·h and t_sim = i_fail·h.
- `ArrayExo`, the tests' stand-in for `Exogenous`, has T_h = K·T_s, a `fingerprint()`
  and manifest_sha256 = None.

The runner does "measure" and "hold" of the update order; `SharedLoop.step` does the rest. It alone
holds the plant (`PlantBatch`), so a controller sees only its `ControllerContext`.

Failure: a lane fails at the first 1 ms substep where |r − z| > fail_threshold or z is
non-finite, or at t_k if its command is non-finite (that command never enters the plant). A failed
lane is frozen and keeps computing on frozen inputs, so the batch never stops or shrinks. Only
element-wise operations and per-lane reductions are used, so a NaN can't reach another lane.
"""

from __future__ import annotations

import csv
import functools
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.controllers.baselines.pid import PID_PARAMS, make_pid
from src.controllers.fuzzy.engine import evaluate
from src.controllers.fuzzy.io import load_system
from src.evaluation.metrics import command_activity, event_relative_iae, event_relative_itae
from src.io.config import load_bounds
from src.io.hashing import sha256_bytes, sha256_file
from src.plant.dynamics import PlantBatch
from src.sim.loop import ControllerContext, SharedLoop, fuzzy_block

_ARM_FILES = {"pid": "pid.yaml", "mamdani": "mamdani_pdi.yaml", "tsk": "tsk_pdi.yaml"}
_FUZZY_PARAMS = ("K_e", "K_edot", "K_u", "K_I", "T_f")  # the fuzzy YAMLs' bounds order
_EXO_ARRAYS = ("r", "mass", "gust", "noise")  # ArrayExo's fingerprint order
_RATIO_TOL = 1e-9  # T_s/h must be a whole number of substeps to within this
_STEP_FIELDS = ("y", "e", "edot", "I", "pre_sat", "T_c", "held")  # (C, S, K) records
_CSV_COLUMNS = ("candidate", "id", "failed", "t_sim", "itae", "iae", "V")


def _frozen(value, dtype) -> np.ndarray:
    """A C-contiguous copy of `value` as `dtype`, set read-only."""
    a = np.array(value, dtype=dtype, order="C", copy=True)
    a.setflags(write=False)
    return a


# --- Arms ----------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Arm:
    """One controller arm: its parameter names and search box, and how to build its controller.

    `build(params, ctx, lane_shape)` returns the arm's `SharedLoop`; params maps each name to a
    (C, 1) array, as `run_batch` gives it. lower and upper are (n,) in `param_names` order.
    Tests may pass any block through their own `build`.
    """

    name: str
    param_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    source_sha256: str
    build: Callable[[Mapping[str, np.ndarray], ControllerContext, tuple], SharedLoop]


def _build_pid(params, ctx, lane_shape):
    return make_pid(ctx, params, lane_shape)


def _build_fuzzy(phi, params, ctx, lane_shape):
    block = fuzzy_block(phi, params["K_e"], params["K_edot"], params["K_u"])
    return SharedLoop(ctx, block, K_I=params["K_I"], T_f=params["T_f"], lane_shape=lane_shape)


def load_arm(name, configs_dir="configs/controllers") -> Arm:
    """Return the arm "pid", "mamdani" or "tsk" from its YAML in `configs_dir`.

    The parameter order is the file's `bounds` order and must be PID_PARAMS, or (K_e, K_edot, K_u,
    K_I, T_f) for a fuzzy arm (ValueError otherwise). A fuzzy arm's Φ is
    functools.partial(evaluate, load_system(path)). source_sha256 is the YAML's hash. A missing
    file raises FileNotFoundError; for the TSK it names the derive script.
    """
    if name not in _ARM_FILES:
        raise ValueError(f"arm: expected one of {sorted(_ARM_FILES)}, got {name!r}")
    path = Path(configs_dir) / _ARM_FILES[name]
    if not path.is_file():
        hint = (" (generate it with `python -m scripts.derive_tsk_consequents`)"
                if name == "tsk" else "")
        raise FileNotFoundError(f"{path}: the {name} arm's file is missing{hint}")
    bounds = load_bounds(path)
    expected = PID_PARAMS if name == "pid" else _FUZZY_PARAMS
    if tuple(bounds) != expected:
        raise ValueError(f"{path.name}: bounds: expected the parameters {expected} in this order, "
                         f"got {tuple(bounds)}")
    if name == "pid":
        build = _build_pid
    else:
        build = functools.partial(_build_fuzzy, functools.partial(evaluate, load_system(path)))
    return Arm(name=name, param_names=expected,
               lower=_frozen([bounds[p][0] for p in expected], np.float64),
               upper=_frozen([bounds[p][1] for p in expected], np.float64),
               source_sha256=sha256_file(path), build=build)


def _box(arm, param):
    i = arm.param_names.index(param)
    return float(arm.lower[i]), float(arm.upper[i])


def check_equal_treatment(arms) -> None:
    """Raise ValueError unless the arms' search boxes treat them equally.

    Checked: T_f has the same bounds in every arm; the integral gain (the PID's K_i, a fuzzy arm's
    K_I) has the same bounds in every arm; the Mamdani and the TSK have the same names and bounds.
    """
    arms = list(arms)
    names = [a.name for a in arms]
    if not arms or len(set(names)) != len(names):
        raise ValueError(f"arms: expected distinct arms, got {names}")
    for label in ("T_f", "integral gain"):
        boxes = {}
        for arm in arms:
            param = label if label == "T_f" else ("K_i" if "K_i" in arm.param_names else "K_I")
            if param not in arm.param_names:
                raise ValueError(f"{arm.name}: no {label} among {arm.param_names}")
            boxes[arm.name] = _box(arm, param)
        if len(set(boxes.values())) != 1:
            raise ValueError(f"{label}: the bounds differ across arms: {boxes}")
    by_name = {a.name: a for a in arms}
    if "mamdani" in by_name and "tsk" in by_name:
        m, t = by_name["mamdani"], by_name["tsk"]
        if (m.param_names != t.param_names or not np.array_equal(m.lower, t.lower)
                or not np.array_equal(m.upper, t.upper)):
            raise ValueError("mamdani and tsk: expected identical parameter names and bounds, got "
                             f"{m.param_names} {m.lower.tolist()} {m.upper.tolist()} and "
                             f"{t.param_names} {t.lower.tolist()} {t.upper.tolist()}")


# --- Exogenous arrays from plain arrays (tests) --------------------------------------------------


def _check_events(events, S):
    """Return events as a tuple of S tuples of floats; ValueError on anything else."""
    if not isinstance(events, (tuple, list)) or len(events) != S \
            or not all(isinstance(e, tuple) for e in events):
        raise ValueError(f"events: expected one tuple of event times per scenario ({S} tuples), "
                         f"got {events!r}")
    return tuple(tuple(float(t) for t in e) for e in events)


@dataclass(frozen=True, eq=False)
class ArrayExo:
    """The fields of `Exogenous` that the runner and `Objective` read, from plain arrays.

    r, mass, noise (S, K); gust (S, N) on the substeps, N = n_sub·K; float64, read-only. n_d is the
    delay in samples, events one tuple of event times per scenario, T_h = K·T_s. It comes from no
    manifest, so manifest_sha256 is None.
    """

    ids: tuple[str, ...]
    r: np.ndarray
    mass: np.ndarray
    gust: np.ndarray
    noise: np.ndarray
    n_d: int
    events: tuple[tuple[float, ...], ...]
    T_s: float
    h: float
    T_h: float
    manifest_sha256: None = None

    def fingerprint(self) -> str:
        """SHA-256 over ids, n_d, T_s, h, the events and the four arrays as '<f8' bytes."""
        header = {"ids": list(self.ids), "n_d": self.n_d, "T_s": self.T_s, "h": self.h,
                  "events": [list(e) for e in self.events],
                  "shapes": {name: list(getattr(self, name).shape) for name in _EXO_ARRAYS}}
        parts = [json.dumps(header, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=True).encode("utf-8")]
        for name in _EXO_ARRAYS:
            parts += [name.encode("ascii"), np.asarray(getattr(self, name), dtype="<f8").tobytes()]
        return sha256_bytes(b"".join(parts))


def exo_from_arrays(r, mass, gust, noise, n_d, events, *, T_s, h, ids=None) -> ArrayExo:
    """Build an `ArrayExo` for tests: r, mass, noise (S, K) and gust (S, n_sub·K), n_sub = T_s/h.

    events is a tuple of S tuples of event times [s]; a flat tuple of floats raises ValueError,
    so one scenario's events can't be read as every scenario's. ids defaults to
    ("s0", "s1", …). ValueError also on a wrong shape, on T_s/h not whole, or on a bad n_d.
    """
    r = _frozen(r, np.float64)
    if r.ndim != 2:
        raise ValueError(f"r: expected shape (S, K), got {r.shape}")
    S, K = r.shape
    ratio = T_s / h
    n_sub = int(round(ratio))
    if n_sub < 1 or abs(ratio - n_sub) > _RATIO_TOL:
        raise ValueError(f"T_s = {T_s} s is not a whole number of substeps h = {h} s")
    arrays = {"mass": _frozen(mass, np.float64), "gust": _frozen(gust, np.float64),
              "noise": _frozen(noise, np.float64)}
    for name, shape in (("mass", (S, K)), ("gust", (S, n_sub * K)), ("noise", (S, K))):
        if arrays[name].shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {arrays[name].shape}")
    if isinstance(n_d, bool) or int(n_d) != n_d or n_d < 0:
        raise ValueError(f"n_d: expected a non-negative integer, got {n_d!r}")
    ids = tuple(f"s{i}" for i in range(S)) if ids is None else tuple(ids)
    if len(ids) != S:
        raise ValueError(f"ids: expected {S} ids, got {len(ids)}")
    return ArrayExo(ids=ids, r=r, **arrays, n_d=int(n_d), events=_check_events(events, S),
                    T_s=float(T_s), h=float(h), T_h=K * float(T_s))


# --- The batch run -------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BatchResult:
    """One lockstep batch of C candidates × S scenarios. K control steps, N substeps.

    Every array is C-contiguous and read-only; float64 unless stated.
    - arm, param_names, params: the arm's name, its parameter names and {name: (C,)}.
    - ids, events: S-tuples from the exogenous set.
    - z (C, S, N): the true altitude at the start of each substep, z[..., 0] = 0. After a lane's
      i_fail it is a record of a frozen lane and no metric reads it.
    - y, e, edot, I, pre_sat, T_c (C, S, K) and held (C, S, K) bool: per control step.
    - failed (C, S) bool; i_fail (C, S) int64, the first failing substep (N if none);
      t_sim = i_fail·h [s]; k_end = ceil(i_fail/n_sub) int64, the control steps simulated.
    - itae [m·s²], iae [m·s], V [N/s] (C, S): censored at fail_threshold; V is 0 for a lane that
      failed at t = 0, where no command was simulated.
    - exo_fingerprint, manifest_sha256 (None without a manifest); timing: controller_s, plant_s,
      other_s, wall_s, cpu_s.
    """

    arm: str
    param_names: tuple[str, ...]
    params: dict[str, np.ndarray]
    ids: tuple[str, ...]
    events: tuple[tuple[float, ...], ...]
    z: np.ndarray
    y: np.ndarray
    e: np.ndarray
    edot: np.ndarray
    I: np.ndarray  # noqa: E741
    pre_sat: np.ndarray
    T_c: np.ndarray
    held: np.ndarray
    failed: np.ndarray
    i_fail: np.ndarray
    t_sim: np.ndarray
    k_end: np.ndarray
    itae: np.ndarray
    iae: np.ndarray
    V: np.ndarray
    exo_fingerprint: str
    manifest_sha256: str | None
    timing: dict[str, float]


def _candidate_params(arm, params):
    """Return ({name: (C,) float64 read-only}, C); ValueError unless every name is a finite (C,) > 0."""
    if set(params) != set(arm.param_names):
        raise ValueError(f"params: expected exactly the names {arm.param_names}, got {sorted(params)}")
    flat = {name: _frozen(params[name], np.float64) for name in arm.param_names}
    shapes = {name: a.shape for name, a in flat.items()}
    first = next(iter(shapes.values()))
    if len(first) != 1 or first[0] < 1 or any(s != first for s in shapes.values()):
        raise ValueError(f"params: expected one (C,) array per name, got the shapes {shapes}")
    for name, a in flat.items():
        if not np.all(np.isfinite(a) & (a > 0.0)):
            raise ValueError(f"params: {name}: expected finite values > 0, got {a.tolist()}")
    return flat, first[0]


def run_batch(arm, params, exo, plant, loop_cfg, *, fail_threshold) -> BatchResult:
    """Run `arm` with C candidates on the S scenarios of `exo`; return the `BatchResult`.

    params is {name: (C,) float64 > 0} with exactly the arm's names. exo is an `Exogenous` or an
    `ArrayExo`; its T_s and h must equal loop_cfg's (ValueError), and K comes from exo.r. plant is
    a `PlantParams`. fail_threshold [m] is the failure rule's error bound, also the value the
    ITAE and IAE are censored at.
    """
    wall0, cpu0 = time.perf_counter(), time.process_time()
    if exo.T_s != loop_cfg.T_s or exo.h != loop_cfg.h:
        raise ValueError(f"exo and loop config disagree on the timing: exo T_s = {exo.T_s}, "
                         f"h = {exo.h}; loop T_s = {loop_cfg.T_s}, h = {loop_cfg.h}")
    fail_threshold = float(fail_threshold)
    if not fail_threshold > 0.0:
        raise ValueError(f"fail_threshold: expected a value > 0 m, got {fail_threshold!r}")
    flat, C = _candidate_params(arm, params)
    r = np.asarray(exo.r, dtype=np.float64)  # (S, K)
    S, K = r.shape
    events = _check_events(exo.events, S)
    T_s, h, n_sub = loop_cfg.T_s, loop_cfg.h, loop_cfg.n_sub
    N = n_sub * K

    # The one reshape: (C,) -> (C, 1), so a parameter broadcasts over the scenario axis only.
    lane_params = {name: a.reshape(C, 1) for name, a in flat.items()}
    ctx = ControllerContext(T_s, plant.feedforward, plant.T_min, plant.T_max)
    ctrl = arm.build(lane_params, ctx, (C, S))
    pb = PlantBatch(plant, mass=exo.mass, gust=exo.gust, noise=exo.noise, n_d=exo.n_d,
                    T_s=T_s, h=h, n_candidates=C)

    # Time-major buffers during the run; moved to (C, S, ·) at the end.
    z_buf = np.empty((K, C, S, n_sub))
    step_buf = {f: np.empty((K, C, S), dtype=np.bool_ if f == "held" else np.float64)
                for f in _STEP_FIELDS}
    alive = np.ones((C, S), dtype=bool)
    i_fail = np.full((C, S), N, dtype=np.int64)
    controller_s = plant_s = 0.0

    for k in range(K):
        r_k = r[:, k]  # (S,)
        t0 = time.perf_counter()
        y = pb.measure()  # (C, S): y_k = z_{k−n_d} + noise[:, k]
        t1 = time.perf_counter()
        T_c = ctrl.step(y, r_k)  # (C, S)
        t2 = time.perf_counter()
        bad = alive & ~np.isfinite(T_c)  # (C, S): a non-finite command is a failure at t_k
        i_fail[bad] = n_sub * k
        alive &= ~bad
        # ZOH over n_sub substeps. A dead lane is inactive, so its state stays frozen; its command
        # is replaced by a finite one, so a NaN never enters the plant.
        z_sub, finite = pb.apply(np.where(alive, T_c, ctx.T_ff), active=alive)  # (C, S, n_sub), (C, S)
        t3 = time.perf_counter()

        trace = ctrl.trace
        step_buf["y"][k] = y
        step_buf["e"][k] = trace.e
        step_buf["edot"][k] = trace.edot
        step_buf["I"][k] = trace.I
        step_buf["pre_sat"][k] = trace.pre_sat
        step_buf["T_c"][k] = T_c
        step_buf["held"][k] = trace.held
        # z at the start of each substep; a dead lane records its frozen z, not a trial substep
        z_buf[k] = np.where(alive[..., None], z_sub, z_sub[..., :1])  # (C, S, n_sub)

        # failure rule on the substep grid: r_k is held over the sample, so r there is repeat(r, n_sub)
        with np.errstate(invalid="ignore"):
            viol = (np.abs(r_k[:, None] - z_sub) > fail_threshold) | ~np.isfinite(z_sub)  # (C, S, n_sub)
        hit = viol.any(axis=-1)  # (C, S)
        new = alive & (hit | ~finite)  # (C, S)
        i_fail[new] = (n_sub * k + np.where(hit, viol.argmax(axis=-1), n_sub))[new]
        alive &= ~new
        plant_s += (t1 - t0) + (t3 - t2)
        controller_s += t2 - t1

    z = _frozen(np.moveaxis(z_buf, 0, 2).reshape(C, S, N), np.float64)  # (C, S, K, n_sub) -> (C, S, N)
    steps = {f: _frozen(np.moveaxis(buf, 0, -1), buf.dtype) for f, buf in step_buf.items()}  # (C, S, K)
    failed = ~alive  # (C, S)
    t_sim = i_fail * h  # (C, S): every time is index·h
    k_end = -(-i_fail // n_sub)  # (C, S) int64: ceil(i_fail/n_sub)

    # ITAE and IAE per group of scenarios with identical events, each with its own tuple
    t = np.arange(N) * h  # (N,)
    r_sub = np.repeat(r, n_sub, axis=1)  # (S, N)
    groups: dict[tuple[float, ...], list[int]] = {}
    for s, ev in enumerate(events):
        groups.setdefault(ev, []).append(s)
    itae = np.empty((C, S))
    iae = np.empty((C, S))
    for ev, idx in groups.items():
        r_g, z_g, i_g = r_sub[idx], z[:, idx], i_fail[:, idx]  # (G, N), (C, G, N), (C, G)
        itae[:, idx] = event_relative_itae(t, r_g, z_g, ev, i_fail=i_g, e_fail=fail_threshold)  # (C, G)
        iae[:, idx] = event_relative_iae(t, r_g, z_g, ev, i_fail=i_g, e_fail=fail_threshold)  # (C, G)
    # A lane that failed at t = 0 has k_end = 0 and no simulated command: its sum is empty, V = 0.
    V = command_activity(steps["T_c"], np.where(i_fail > 0, t_sim, 1.0), k_end)  # (C, S)

    wall_s = time.perf_counter() - wall0
    timing = {"controller_s": controller_s, "plant_s": plant_s,
              "other_s": wall_s - controller_s - plant_s, "wall_s": wall_s,
              "cpu_s": time.process_time() - cpu0}
    return BatchResult(
        arm=arm.name, param_names=tuple(arm.param_names), params=flat,
        ids=tuple(exo.ids), events=events, z=z, **steps,
        failed=_frozen(failed, np.bool_), i_fail=_frozen(i_fail, np.int64),
        t_sim=_frozen(t_sim, np.float64), k_end=_frozen(k_end, np.int64),
        itae=_frozen(itae, np.float64), iae=_frozen(iae, np.float64), V=_frozen(V, np.float64),
        exo_fingerprint=exo.fingerprint(), manifest_sha256=exo.manifest_sha256, timing=timing,
    )


def write_records(result, run_dir, *, trajectories) -> None:
    """Write `runs.csv` into run_dir, one row per lane: candidate, id, failed, t_sim, itae, iae, V.

    With trajectories=True it also writes `trajectories.npz` (savez_compressed): z, the per-step
    records, failed, i_fail and k_end. Nothing is printed. A file that already exists raises
    FileExistsError: a run's record is never overwritten.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    C, S = result.failed.shape
    with open(run_dir / "runs.csv", "x", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(_CSV_COLUMNS)
        for c in range(C):
            for s in range(S):
                writer.writerow([c, result.ids[s], int(result.failed[c, s]), repr(float(result.t_sim[c, s])),
                                 repr(float(result.itae[c, s])), repr(float(result.iae[c, s])),
                                 repr(float(result.V[c, s]))])
    if trajectories:
        with open(run_dir / "trajectories.npz", "xb") as fh:
            np.savez_compressed(fh, z=result.z, **{f: getattr(result, f) for f in _STEP_FIELDS},
                                failed=result.failed, i_fail=result.i_fail, k_end=result.k_end)
