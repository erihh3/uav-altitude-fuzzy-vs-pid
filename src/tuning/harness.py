"""pycma ask/tell harness: exactly N/8 generations, every objective call counted.

CMA-ES keeps a Gaussian (a mean, a covariance matrix and a step size σ), samples λ candidates from
it, ranks them by f and moves the Gaussian towards the better ones; one such cycle is a generation.
Through pycma's ask/tell interface this module owns the loop: `ask()` gives a generation's λ
candidates, `tell(X, f)` gives back their f values, and pycma's own stopping rules are recorded but
never obeyed.

What the harness guarantees, for every controller alike:

- **One code path.** A controller is data here: the objective is any callable, and no controller
  name appears in this module's source.
- **One options dict.** pycma gets `spec.options` as the tuning file holds it, plus `seed`; nothing
  else is passed.
- **Every candidate counted, three ways:** the objective's own counter, pycma's `countevals` and the
  rows logged, checked after each generation and at the end. The objective is called nowhere else,
  and pycma's final mean is never evaluated.
- **Seeds.** pycma's `seed` option seeds numpy's *global* generator, which its sampler then draws
  from. So run one optimiser at a time per process, and let nothing else draw from `np.random`'s
  global state between two `ask` calls. The initial mean comes from its own `Generator`
  (`SeedSequence(seed, spawn_key=(0,))`), so it doesn't touch that state.

A restart's parameter set is the θ of its best counted candidate; on a tie the earlier one wins.
`save_restart` and `load_restart` keep one restart as one compressed `.npz`, written once and never
overwritten, and read back bit for bit without pickle. The jobs and the process pool are in
src/tuning/tuning.py.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cma
import numpy as np

_BOX_TOL = 1e-12  # an asked coordinate may leave [0, 1] by at most this; it is then clipped

# The .npz layout: every RestartResult field under its own name, plus `format`.
_NPZ_FORMAT = 1
_ARRAY_FIELDS = {"x0": np.float64, "X": np.float64, "theta": np.float64, "f": np.float64, "J": np.float64,
                 "n_fail": np.int64, "sigma": np.float64, "best_so_far": np.float64,
                 "x_best": np.float64, "theta_best": np.float64}
_INT_FIELDS = ("seed", "n", "lam", "n_evals", "i_best", "n_fail_best")
_FLOAT_FIELDS = ("f_best", "J_best", "bound_excess", "cpu_s", "wall_s")
_TEXT_FIELDS = ("label", "first_stop")  # first_stop as JSON: null, or [generation, pycma's stop dict]


class HarnessError(RuntimeError):
    """A broken harness guarantee: the count, the box, the options, the package version or a non-finite f."""


def _frozen(value, dtype=np.float64) -> np.ndarray:
    """A C-contiguous copy of `value` as `dtype`, set read-only."""
    a = np.array(value, dtype=dtype, order="C", copy=True)
    a.setflags(write=False)
    return a


def population_size(n) -> int:
    """pycma's default population size λ = 4 + ⌊3·ln n⌋: 8 for n = 4 and n = 5."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n: expected a positive integer, got {n!r}")
    return 4 + math.floor(3.0 * math.log(n))


def initial_mean(seed, n, spec) -> np.ndarray:
    """The restart's initial mean, (n,) float64, uniform on [spec.x0_low, spec.x0_high].

    Drawn from Generator(PCG64(SeedSequence(seed, spawn_key=spec.x0_spawn_key))), a stream of its
    own. Two arms with the same seed get the same leading values, so two arms with the same n start
    from the same mean.
    """
    stream = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=spec.x0_spawn_key)))
    return stream.uniform(spec.x0_low, spec.x0_high, n)  # (n,)


@dataclass(frozen=True, eq=False)
class RestartResult:
    """One restart: every counted candidate in evaluation order (generation g = rows lam·g … lam·g + lam − 1).

    X and theta (n_evals, n) float64: the normalised candidates as evaluated and their decoded
    parameters; f, J (n_evals,) float64; n_fail (n_evals,) int64; sigma (n_evals/lam,) float64, the
    step size after each tell; best_so_far (n_evals,), the running minimum of f. i_best is the first
    index of that minimum, and x_best, theta_best, f_best, J_best and n_fail_best are its row.
    first_stop is (g, pycma's stop dict) at the first generation where pycma's own stopping rules
    would have fired, or None: recorded, never acted on. bound_excess is the largest distance of an
    asked coordinate outside [0, 1] before the clip. cpu_s and wall_s time the whole restart.
    Arrays are C-contiguous and read-only.
    """

    label: str
    seed: int
    n: int
    lam: int
    n_evals: int
    x0: np.ndarray
    X: np.ndarray
    theta: np.ndarray
    f: np.ndarray
    J: np.ndarray
    n_fail: np.ndarray
    sigma: np.ndarray
    best_so_far: np.ndarray
    i_best: int
    x_best: np.ndarray
    theta_best: np.ndarray
    f_best: float
    J_best: float
    n_fail_best: int
    first_stop: tuple[int, dict] | None
    bound_excess: float
    cpu_s: float
    wall_s: float


def _count(objective) -> int:
    count = getattr(objective, "n_evals", None)
    if isinstance(count, bool) or not isinstance(count, int):
        raise HarnessError(f"objective.n_evals: expected an int counter, got {count!r}")
    return count


def _preflight(n, *, seed, n_evals, spec) -> int:
    """The population size λ for dimension n, after the checks every restart passes before it runs.

    HarnessError if `cma.__version__` differs from the spec's, if n_evals isn't a positive multiple
    of λ, if the spec's popsize isn't λ, or if the seed isn't a positive int.
    """
    lam = population_size(n)
    if cma.__version__ != spec.cma_version:
        raise HarnessError(f"cma {cma.__version__} is installed; the tuning file pins {spec.cma_version}")
    if isinstance(n_evals, bool) or not isinstance(n_evals, int) or n_evals < lam or n_evals % lam != 0:
        raise HarnessError(f"n_evals = {n_evals!r}: expected a positive multiple of the population size {lam}")
    if spec.options["popsize"] != lam:
        raise HarnessError(f"options popsize = {spec.options['popsize']!r}; the rule 4 + floor(3*ln({n})) gives {lam}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 1:
        raise HarnessError(f"seed = {seed!r}: expected a positive int (pycma reads 0 as 'seed from the clock')")
    return lam


def run_restart(objective, n, *, seed, n_evals, spec, label="") -> RestartResult:
    """Run one CMA-ES restart of exactly n_evals counted evaluations and return its record.

    objective: any callable X (λ, n) -> an object with .theta (λ, n), .f, .J and .n_fail (λ,), and
    with an int attribute n_evals that grows by λ on every call. n is the search dimension, seed the
    restart's seed (a positive int), spec the `TuningSpec`. Each generation: ask; check λ rows of n
    finite values within 1e-12 of [0, 1] and clip them; call the objective once; check that its
    counter grew by λ and that f is finite; tell pycma the candidates as asked. HarnessError on any
    broken check, and before anything runs if `cma.__version__` differs from the spec's, if n_evals
    isn't a positive multiple of λ, or if the spec's popsize isn't λ.
    """
    lam = _preflight(n, seed=seed, n_evals=n_evals, spec=spec)
    generations = n_evals // lam

    wall_0, cpu_0 = time.perf_counter(), time.process_time()
    x0 = initial_mean(seed, n, spec)  # (n,)
    options = copy.deepcopy(dict(spec.options))  # as the file holds them ...
    options["seed"] = seed  # ... plus the seed; nothing else
    es = cma.CMAEvolutionStrategy(x0.copy(), spec.sigma0, options)
    if es.popsize != lam:
        raise HarnessError(f"pycma's popsize is {es.popsize}; expected {lam}")
    # pycma's stop() reads option changes from this file if it exists; such options would not be
    # the tuning file's, so refuse to run beside one.
    signals = es.opts.get("signals_filename")
    if signals and os.path.isfile(str(signals)):
        raise HarnessError(f"{signals}: pycma would read options from this file; remove it")

    X_all = np.empty((n_evals, n), dtype=np.float64)
    theta_all = np.empty((n_evals, n), dtype=np.float64)
    f_all = np.empty(n_evals, dtype=np.float64)
    J_all = np.empty(n_evals, dtype=np.float64)
    n_fail_all = np.empty(n_evals, dtype=np.int64)
    sigma = np.empty(generations, dtype=np.float64)
    first_stop = None
    bound_excess = 0.0
    logged = 0
    count_0 = _count(objective)

    for g in range(generations):
        asked = es.ask()  # a list of λ arrays (n,), already inside the box (pycma's bound transform)
        X = np.array(asked, dtype=np.float64)  # (λ, n), a copy
        if X.shape != (lam, n) or not np.all(np.isfinite(X)):
            raise HarnessError(f"generation {g}: expected {lam} finite candidates of dimension {n}, "
                               f"got an array of shape {X.shape}")
        excess = float(max(0.0, (-X).max(), (X - 1.0).max()))
        if excess > _BOX_TOL:
            raise HarnessError(f"generation {g}: a candidate is {excess:.3e} outside [0, 1] (limit {_BOX_TOL})")
        bound_excess = max(bound_excess, excess)
        X = np.clip(X, 0.0, 1.0)  # (λ, n)

        before = _count(objective)
        ev = objective(X)  # the only objective call in this module
        counted = _count(objective) - before
        if counted != lam:
            raise HarnessError(f"generation {g}: the objective counted {counted} evaluations for {lam} candidates")
        f = np.asarray(ev.f, dtype=np.float64)  # (λ,)
        if f.shape != (lam,) or not np.all(np.isfinite(f)):
            raise HarnessError(f"generation {g}: expected {lam} finite f values, got {f.tolist()}")
        theta = np.asarray(ev.theta, dtype=np.float64)  # (λ, n)
        J = np.asarray(ev.J, dtype=np.float64)  # (λ,)
        n_fail = np.asarray(ev.n_fail, dtype=np.int64)  # (λ,)
        if theta.shape != (lam, n) or J.shape != (lam,) or n_fail.shape != (lam,):
            raise HarnessError(f"generation {g}: expected theta ({lam}, {n}) and J, n_fail ({lam},), got "
                               f"{theta.shape}, {J.shape}, {n_fail.shape}")

        es.tell(asked, list(f))  # the candidates as asked, so pycma finds its own internal points

        rows = slice(g * lam, (g + 1) * lam)
        X_all[rows], theta_all[rows], f_all[rows], J_all[rows], n_fail_all[rows] = X, theta, f, J, n_fail
        logged += lam
        sigma[g] = float(es.sigma)
        if not (_count(objective) - count_0 == es.countevals == logged == (g + 1) * lam
                and es.countiter == g + 1):
            raise HarnessError(f"generation {g}: counts differ: objective {_count(objective) - count_0}, "
                               f"pycma {es.countevals} in {es.countiter} iterations, logged {logged}")
        stop = es.stop()  # read once per generation, only for the record
        if stop and first_stop is None:
            first_stop = (g, dict(stop))

    grown = _count(objective) - count_0
    if not (grown == es.countevals == logged == n_evals and es.countiter == generations):
        raise HarnessError(f"expected exactly {n_evals} evaluations in {generations} generations; objective "
                           f"{grown}, pycma {es.countevals} in {es.countiter} iterations, logged {logged}")
    cpu_s, wall_s = time.process_time() - cpu_0, time.perf_counter() - wall_0

    i_best = int(np.argmin(f_all))  # the first index of the minimum: a tie keeps the earlier evaluation
    return RestartResult(
        label=str(label), seed=seed, n=int(n), lam=lam, n_evals=n_evals, x0=_frozen(x0),
        X=_frozen(X_all), theta=_frozen(theta_all), f=_frozen(f_all), J=_frozen(J_all),
        n_fail=_frozen(n_fail_all, np.int64), sigma=_frozen(sigma),
        best_so_far=_frozen(np.minimum.accumulate(f_all)), i_best=i_best,
        x_best=_frozen(X_all[i_best]), theta_best=_frozen(theta_all[i_best]),
        f_best=float(f_all[i_best]), J_best=float(J_all[i_best]), n_fail_best=int(n_fail_all[i_best]),
        first_stop=first_stop, bound_excess=bound_excess, cpu_s=cpu_s, wall_s=wall_s)


# --- Storage: one restart, one .npz --------------------------------------------------------------


def _plain(value):
    """json.dumps fallback for pycma's stop values: a numpy scalar as its Python value, else its repr."""
    item = getattr(value, "item", None)
    return item() if callable(item) else repr(value)


def save_restart(result, path) -> None:
    """Write a `RestartResult` to `path` as one compressed .npz; FileExistsError if `path` exists.

    Every field is stored under its own name: the arrays as float64 (n_fail int64), the integers and
    floats as 0-d arrays, the label and first_stop (as JSON) as text. Nothing is pickled, and a
    restart is never overwritten: the file is created with mode "x", and removed again if the write
    fails, so a file that exists is a complete one.
    """
    stop = None if result.first_stop is None else [int(result.first_stop[0]), dict(result.first_stop[1])]
    fields = {name: np.asarray(getattr(result, name), dtype=dtype) for name, dtype in _ARRAY_FIELDS.items()}
    fields.update({name: np.array(int(getattr(result, name)), dtype=np.int64) for name in _INT_FIELDS})
    fields.update({name: np.array(float(getattr(result, name)), dtype=np.float64) for name in _FLOAT_FIELDS})
    fields["label"] = np.array(str(result.label))
    fields["first_stop"] = np.array(json.dumps(stop, default=_plain))
    fields["format"] = np.array(_NPZ_FORMAT, dtype=np.int64)
    path = Path(path)
    with open(path, "xb") as fh:
        try:
            np.savez_compressed(fh, **fields)
        except BaseException:
            fh.close()
            path.unlink(missing_ok=True)
            raise


def load_restart(path) -> RestartResult:
    """Read the `RestartResult` that `save_restart` wrote to `path`, every field bit for bit.

    HarnessError if the file holds other names than the layout's, another format number, or arrays
    whose shapes don't fit its n, lam and n_evals.
    """
    expected = {*_ARRAY_FIELDS, *_INT_FIELDS, *_FLOAT_FIELDS, *_TEXT_FIELDS, "format"}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != expected:
            raise HarnessError(f"{path}: expected the fields {sorted(expected)}, got {sorted(data.files)}")
        raw = {name: data[name] for name in expected}
    if int(raw["format"]) != _NPZ_FORMAT:
        raise HarnessError(f"{path}: format {int(raw['format'])}; this code reads format {_NPZ_FORMAT}")
    values = {name: _frozen(raw[name], dtype) for name, dtype in _ARRAY_FIELDS.items()}
    values.update({name: int(raw[name]) for name in _INT_FIELDS})
    values.update({name: float(raw[name]) for name in _FLOAT_FIELDS})
    values["label"] = str(raw["label"].item())
    stop = json.loads(str(raw["first_stop"].item()))
    values["first_stop"] = None if stop is None else (int(stop[0]), dict(stop[1]))
    n, lam, n_evals = values["n"], values["lam"], values["n_evals"]
    if lam < 1 or n_evals < lam or n_evals % lam != 0:
        raise HarnessError(f"{path}: n_evals = {n_evals} is not a positive multiple of lam = {lam}")
    shapes = {"x0": (n,), "X": (n_evals, n), "theta": (n_evals, n), "f": (n_evals,), "J": (n_evals,),
              "n_fail": (n_evals,), "sigma": (n_evals // lam,), "best_so_far": (n_evals,),
              "x_best": (n,), "theta_best": (n,)}
    for name, shape in shapes.items():
        if values[name].shape != shape:
            raise HarnessError(f"{path}: {name}: expected shape {shape}, got {values[name].shape}")
    return RestartResult(**values)

