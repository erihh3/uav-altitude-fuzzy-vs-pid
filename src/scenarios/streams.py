"""SeedSequence expansion into gust and noise arrays.

Each scenario seed is expanded by `SeedSequence(seed).spawn(2)` into two independent streams: child 0
feeds the gust phases, child 1 the measurement noise, each as `Generator(PCG64(child))`. SeedSequence
hashes the seed into well-mixed entropy, so the two children (and two seeds) give statistically
independent streams, and a noise draw can never shift the gust phases. Each stream makes exactly one
draw per scenario: 4 phases, and all K noise samples even if the run later fails.

`build_exogenous` builds the exogenous arrays of a whole scenario set once, before any controller runs,
and takes no arm or controller argument, by design: every arm gets the same object, so a paired ratio
compares controllers, not luck (common random numbers). The arrays are read-only and their SHA-256
`fingerprint()` goes into every summary.json, so a run can assert one realisation across controllers,
processes and machines.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from src.plant.disturbances import draw_gust_phases, gust_force, mass_profile, midpoint_times
from src.plant.sensors import draw_noise, n_delay_samples

_RATIO_TOL = 1e-9  # T_h/T_s and T_s/h must be whole numbers to within this
_GRID_TOL = 1e-9  # s: a step time or t_drop must sit on the T_s grid to within this
_N_PHASES = 4  # one phase per gust sinusoid
_ARRAYS = ("r", "mass", "gust_phases", "gust", "noise")  # the fingerprint's fixed order


def seed_streams(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """(gust_rng, noise_rng) for one scenario seed: `SeedSequence(seed).spawn(2)`, children 0 and 1, each
    wrapped as `Generator(PCG64(child))` with the bit generator named explicitly."""
    if isinstance(seed, bool) or int(seed) != seed or seed < 0:
        raise ValueError(f"seed: expected a non-negative integer, got {seed!r}")
    gust_child, noise_child = np.random.SeedSequence(int(seed)).spawn(2)
    return np.random.Generator(np.random.PCG64(gust_child)), np.random.Generator(np.random.PCG64(noise_child))


def _whole(ratio: float, what: str) -> int:
    n = int(round(ratio))
    if n < 1 or abs(ratio - n) > _RATIO_TOL:
        raise ValueError(f"{what} = {ratio!r} is not a positive whole number")
    return n


def _grid(T_s, h, T_h) -> tuple[int, int, int]:
    """(K, n_sub, N): control steps, substeps per step and substeps; ValueError if a ratio isn't whole."""
    K = _whole(T_h / T_s, "T_h/T_s")
    n_sub = _whole(T_s / h, "T_s/h")
    return K, n_sub, n_sub * K


def _grid_index(t: float, T_s: float, K: int, what: str) -> int:
    """k = round(t/T_s); ValueError if t is off the T_s grid (1e-9 s) or k is not inside (0, K)."""
    k = int(round(t / T_s))
    if abs(t - k * T_s) > _GRID_TOL:
        raise ValueError(f"{what} = {t} s is not a multiple of T_s = {T_s} s")
    if not 0 < k < K:
        raise ValueError(f"{what} = {t} s is not inside (0, {K * T_s}) s")
    return k


def reference_profile(scenario, *, K, T_s) -> np.ndarray:
    """r [m] on the control grid, shape (K,): r[k] = r0 + Σ_j Δr_j·[k >= round(t_j/T_s)].

    The 1 ms grid is exactly `np.repeat(r, n_sub, -1)`. ValueError if a step time is off the T_s grid
    or not inside (0, K·T_s).
    """
    r = np.full(K, scenario.r0, dtype=np.float64)
    for j, (t_j, dr_j) in enumerate(scenario.steps):
        r[_grid_index(t_j, T_s, K, f"{scenario.id}: step {j} time"):] += dr_j
    return r


def scenario_arrays(scenario, plant, *, T_s, h, T_h) -> dict[str, np.ndarray]:
    """The exogenous arrays of one scenario: {"r": (K,), "mass": (K,), "gust_phases": (4,), "gust": (N,),
    "noise": (K,)}, float64, each from the plant's function on this scenario's own streams.

    They depend only on the scenario and the plant, never on the other scenarios of the set or on their
    order, so a row of `build_exogenous` equals this dict for its scenario.
    """
    K, _, N = _grid(T_s, h, T_h)
    if scenario.t_drop is not None:
        _grid_index(scenario.t_drop, T_s, K, f"{scenario.id}: t_drop")
    gust_rng, noise_rng = seed_streams(scenario.seed)
    phases = draw_gust_phases(gust_rng, _N_PHASES)  # the gust stream's only draw
    noise = draw_noise(noise_rng, scenario.sigma, K)  # the noise stream's only draw: all K samples
    gust = gust_force(midpoint_times(N, h), phases, scenario.kappa_w, scenario.t_c, **plant.gust_kwargs())
    return {
        "r": reference_profile(scenario, K=K, T_s=T_s),
        "mass": mass_profile(K, T_s, scenario.m_before, scenario.m_after, scenario.t_drop),
        "gust_phases": phases,
        "gust": gust,
        "noise": noise,
    }


def _frozen(value, dtype) -> np.ndarray:
    """A C-contiguous copy of `value` as `dtype`, set read-only."""
    a = np.array(value, dtype=dtype, order="C", copy=True)
    a.setflags(write=False)
    return a


def _cell_index(cells) -> np.ndarray:
    """Number the cells 0, 1, … in first-appearance order, shape (S,) int64."""
    order: dict[str, int] = {}
    return np.array([order.setdefault(c, len(order)) for c in cells], dtype=np.int64)


@dataclass(frozen=True, eq=False)
class Exogenous:
    """The exogenous arrays of one scenario set, in manifest order. S = number of scenarios.

    Every array is float64 unless stated, C-contiguous and read-only; the candidate axis C broadcasts
    over S. r, mass, noise (S, K); gust_phases (S, 4); gust (S, N) on the substep midpoints; seeds and
    cell_index (S,) int64, cell_index numbering the cells in first-appearance order; n_d the set's one
    delay in samples; events one tuple per scenario, for `event_relative_itae(t, r, z, events)`.
    """

    ids: tuple[str, ...]
    cells: tuple[str, ...]
    seeds: np.ndarray  # (S,) int64
    cell_index: np.ndarray  # (S,) int64
    r: np.ndarray  # (S, K) m
    mass: np.ndarray  # (S, K) kg
    gust_phases: np.ndarray  # (S, 4) rad
    gust: np.ndarray  # (S, N) N
    noise: np.ndarray  # (S, K) m
    n_d: int  # samples
    events: tuple[tuple[float, ...], ...]  # s, one tuple per scenario
    T_s: float  # s
    h: float  # s
    T_h: float  # s
    K: int
    N: int
    manifest_version: str
    manifest_sha256: str

    def __post_init__(self):
        S = len(self.ids)
        expected = {"r": (S, self.K), "mass": (S, self.K), "gust_phases": (S, _N_PHASES),
                    "gust": (S, self.N), "noise": (S, self.K)}
        for name, shape in expected.items():
            object.__setattr__(self, name, _frozen(getattr(self, name), np.float64))
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {getattr(self, name).shape}")
        for name in ("seeds", "cell_index"):
            object.__setattr__(self, name, _frozen(getattr(self, name), np.int64))
            if getattr(self, name).shape != (S,):
                raise ValueError(f"{name}: expected shape {(S,)}, got {getattr(self, name).shape}")
        if len(self.cells) != S or len(self.events) != S:
            raise ValueError(f"cells and events: expected {S} entries each, "
                             f"got {len(self.cells)} and {len(self.events)}")
        if not all(isinstance(e, tuple) for e in self.events):
            raise ValueError("events: expected one tuple of event times per scenario")

    def fingerprint(self) -> str:
        """SHA-256 over ids, seeds, n_d, T_s, h and the five arrays as '<f8' bytes, in a fixed order.

        Equal fingerprints mean bitwise-equal realisations; every summary.json records it.
        """
        digest = hashlib.sha256()
        header = {"ids": list(self.ids), "seeds": [int(s) for s in self.seeds], "n_d": int(self.n_d),
                  "T_s": float(self.T_s), "h": float(self.h),
                  "shapes": {name: list(getattr(self, name).shape) for name in _ARRAYS}}
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
        for name in _ARRAYS:
            digest.update(name.encode("ascii"))
            for row in getattr(self, name):  # row by row: no copy of the whole (S, N) gust array
                digest.update(np.asarray(row, dtype="<f8").tobytes())
        return digest.hexdigest()

    def select(self, indices) -> Exogenous:
        """The scenarios at `indices` (distinct, in the given order) as a new Exogenous, with copied arrays.

        cell_index is renumbered in first-appearance order; manifest_version and manifest_sha256 stay
        those of the source set.
        """
        idx = [int(i) for i in indices]
        S = len(self.ids)
        if not idx or len(set(idx)) != len(idx) or not all(0 <= i < S for i in idx):
            raise ValueError(f"indices: expected distinct integers in [0, {S}), got {idx}")
        cells = tuple(self.cells[i] for i in idx)
        return Exogenous(
            ids=tuple(self.ids[i] for i in idx), cells=cells,
            seeds=self.seeds[idx], cell_index=_cell_index(cells),
            r=self.r[idx], mass=self.mass[idx], gust_phases=self.gust_phases[idx],
            gust=self.gust[idx], noise=self.noise[idx],
            n_d=self.n_d, events=tuple(self.events[i] for i in idx),
            T_s=self.T_s, h=self.h, T_h=self.T_h, K=self.K, N=self.N,
            manifest_version=self.manifest_version, manifest_sha256=self.manifest_sha256,
        )


def build_exogenous(manifest, plant, *, T_s, h, T_h) -> Exogenous:
    """The exogenous arrays of every scenario of `manifest`, in manifest order.

    No arm or controller argument, by design: the runner calls this once per scenario set and process,
    before any controller runs, and passes the same object to every arm. ValueError if T_h/T_s or T_s/h
    is not a whole number, if a step time, t_drop or d is off the T_s grid (1e-9), or if the set mixes
    delays. At the study's values K = 2,400 and N = 24,000.
    """
    K, _, N = _grid(T_s, h, T_h)
    scenarios = manifest.scenarios
    delays = {n_delay_samples(s.d, T_s) for s in scenarios}  # ValueError if a d is off the grid
    if len(delays) != 1:
        raise ValueError(f"the set mixes delays: n_d in {sorted(delays)}; one delay per set")
    S = len(scenarios)
    out = {"r": np.empty((S, K)), "mass": np.empty((S, K)), "gust_phases": np.empty((S, _N_PHASES)),
           "gust": np.empty((S, N)), "noise": np.empty((S, K))}
    for i, scenario in enumerate(scenarios):
        for name, row in scenario_arrays(scenario, plant, T_s=T_s, h=h, T_h=T_h).items():
            out[name][i] = row
    cells = tuple(s.cell for s in scenarios)
    return Exogenous(
        ids=tuple(s.id for s in scenarios), cells=cells,
        seeds=np.array([s.seed for s in scenarios], dtype=np.int64), cell_index=_cell_index(cells),
        **out,
        n_d=delays.pop(), events=tuple(s.events for s in scenarios),
        T_s=float(T_s), h=float(h), T_h=float(T_h), K=K, N=N,
        manifest_version=manifest.version, manifest_sha256=manifest.file_sha256,
    )
