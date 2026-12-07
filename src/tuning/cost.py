"""Cost J and tuning objective f = J + 100·n_fail.

The same code scores every candidate of every controller, so equal treatment holds by construction:

    J(θ) = (1/|T|) · Σ_{s∈T} [ ln ITAE_s(θ) + λ_V · V_s(θ) / V_ref ]
    f(θ) = J(θ) + 100 · n_fail(θ)

- ITAE_s is the event-relative ITAE of scenario s, censored after a failure, and V_s its
  command activity in N/s. Taking the log makes J a geometric mean over the scenarios.
- **Failure dominance:** J ≤ 14.634 for every candidate, so adding 100 per failed
  scenario ranks fewer failures first and J second. CMA-ES only uses the ranking within a generation.
- **Search space:** every parameter is searched in normalised log space x ∈ [0, 1],
  θ = 10^(log₁₀ lo + x·(log₁₀ hi − log₁₀ lo)); `decode` maps a generation X (C, n) to θ (C, n).
- `Objective` is f(x) of one controller on one scenario set, what the harness calls. Every candidate
  of every call counts in `n_evals`; the harness asserts exactly N.
- `score_theta` is the one path from parameter values θ to (J, n_fail, f): `Objective` calls it for
  every counted candidate. It counts nothing itself.
- CostError is the harness's assertion: a non-finite J, or J ≤ J_floor (−85).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.sim.run import BatchResult, run_batch

_T_H_TOL = 1e-9  # s: the scenario set's horizon must equal the loop config's to within this


class CostError(RuntimeError):
    """A candidate whose J is non-finite or ≤ J_floor (−85): the harness's assertion."""


def _frozen(value, dtype=np.float64) -> np.ndarray:
    """A C-contiguous copy of `value` as `dtype`, set read-only."""
    a = np.array(value, dtype=dtype, order="C", copy=True)
    a.setflags(write=False)
    return a


def decode(X, lower, upper) -> np.ndarray:
    """Map a generation X (C, n) in [0, 1] to θ (C, n) = 10**(log10 lo + X·(log10 hi − log10 lo)).

    lower and upper are (n,) with 0 < lower < upper (the arm's log-uniform box, in parameter order).
    ValueError if X is not (C, n) with C ≥ 1, or holds a value outside [0, 1] or a NaN.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if lower.ndim != 1 or lower.size == 0 or upper.shape != lower.shape:
        raise ValueError(f"lower, upper: expected two (n,) arrays, got shapes {lower.shape} and {upper.shape}")
    if not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower > 0.0) & (lower < upper)):
        raise ValueError(f"lower, upper: expected 0 < lower < upper, got {lower.tolist()} and {upper.tolist()}")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] != lower.size:
        raise ValueError(f"X: expected shape (C, {lower.size}) with C >= 1, got {X.shape}")
    inside = (X >= 0.0) & (X <= 1.0)  # (C, n); False for NaN
    if not np.all(inside):
        c, i = (int(j) for j in np.argwhere(~inside)[0])
        raise ValueError(f"X: expected values in [0, 1], got {X[c, i]!r} at candidate {c}, parameter {i}")
    log_lo, log_hi = np.log10(lower), np.log10(upper)  # (n,)
    return 10.0 ** (log_lo + X * (log_hi - log_lo))  # (C, n)


def cost_terms(itae, V, spec) -> np.ndarray:
    """Per-lane cost terms ln ITAE_s + λ_V·V_s/V_ref, shape (C, S), from itae [m·s²] and V [N/s] (C, S).

    A zero, negative or NaN ITAE gives a non-finite term, which `objective_values` turns into a
    CostError; no warning is raised here.
    """
    itae = np.asarray(itae, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if itae.ndim != 2 or itae.shape[0] < 1 or itae.shape[1] < 1 or V.shape != itae.shape:
        raise ValueError(f"itae, V: expected two (C, S) arrays, got shapes {itae.shape} and {V.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(itae) + spec.lambda_V * V / spec.V_ref  # (C, S)


def objective_values(itae, V, failed, spec):
    """Return (J (C,), n_fail (C,) int64, f (C,)) for C candidates on S scenarios.

    itae, V and failed are (C, S), failed bool. J is the mean of the cost terms over S; n_fail counts
    the failed scenarios; f = J + fail_penalty·n_fail. CostError if any J is non-finite or ≤ J_floor.
    """
    terms = cost_terms(itae, V, spec)  # (C, S)
    failed = np.asarray(failed)
    if failed.dtype != np.bool_ or failed.shape != terms.shape:
        raise ValueError(f"failed: expected a bool array of shape {terms.shape}, got {failed.dtype} {failed.shape}")
    J = terms.mean(axis=1)  # (C,)
    bad = ~(np.isfinite(J) & (J > spec.J_floor))  # (C,); a NaN J is bad
    if np.any(bad):
        idx = np.flatnonzero(bad)
        raise CostError(f"J of candidate(s) {idx.tolist()}: {J[idx].tolist()}; expected finite values "
                        f"> J_floor = {spec.J_floor}")
    n_fail = failed.sum(axis=1, dtype=np.int64)  # (C,)
    f = J + spec.fail_penalty * n_fail  # (C,)
    return J, n_fail, f


def _check_horizon(exo, loop_cfg) -> None:
    if not abs(float(exo.T_h) - float(loop_cfg.T_h)) <= _T_H_TOL:
        raise ValueError(f"exo.T_h = {exo.T_h} s differs from the loop config's T_h = {loop_cfg.T_h} s")


def score_theta(arm, theta, exo, plant, loop_cfg, spec):
    """Run C parameter sets θ (C, n) of one arm on a scenario set; return (batch, J, n_fail, f).

    theta holds parameter values in the arm's parameter order, not normalised positions. One
    lockstep batch of C × S lanes runs with the spec's error threshold as the failure rule; J and f
    are (C,) float64 and n_fail (C,) int64, from `objective_values` (CostError as there). Nothing
    is counted here: `Objective` counts its candidates before it calls this.
    """
    _check_horizon(exo, loop_cfg)
    theta = np.asarray(theta, dtype=np.float64)
    n = len(arm.param_names)
    if theta.ndim != 2 or theta.shape[0] < 1 or theta.shape[1] != n:
        raise ValueError(f"theta: expected shape (C, {n}) with C >= 1, got {theta.shape}")
    params = {name: theta[:, i] for i, name in enumerate(arm.param_names)}  # {name: (C,)}
    batch = run_batch(arm, params, exo, plant, loop_cfg, fail_threshold=spec.error_threshold)  # lanes (C, S)
    J, n_fail, f = objective_values(batch.itae, batch.V, batch.failed, spec)  # (C,) each
    return batch, J, n_fail, f


@dataclass(frozen=True, eq=False)
class Evaluation:
    """One `Objective` call: X and θ (C, n); f, J (C,); n_fail (C,) int64; the batch it ran.

    Arrays are float64 unless stated, C-contiguous and read-only.
    """

    X: np.ndarray
    theta: np.ndarray
    f: np.ndarray
    J: np.ndarray
    n_fail: np.ndarray
    batch: BatchResult


class Objective:
    """f(x) of one arm on one scenario set: one lockstep batch of C × S lanes per call.

    exo is an `Exogenous` (or an `ArrayExo` in tests); its horizon T_h must equal loop_cfg.T_h
    (ValueError). spec is the `CostSpec`; its error threshold is the failure rule's and the value
    the ITAE is censored at. n_evals grows by C on every call, before the batch runs, so a call whose
    J then raises CostError still counts its candidates: nothing escapes the count.
    """

    def __init__(self, arm, exo, plant, loop_cfg, spec):
        _check_horizon(exo, loop_cfg)
        self.arm = arm
        self.exo = exo
        self.plant = plant
        self.loop_cfg = loop_cfg
        self.spec = spec
        self.n_evals = 0

    def __call__(self, X) -> Evaluation:
        X = _frozen(X)  # (C, n)
        theta = _frozen(decode(X, self.arm.lower, self.arm.upper))  # (C, n)
        self.n_evals += theta.shape[0]  # every candidate of every call counts
        batch, J, n_fail, f = score_theta(self.arm, theta, self.exo, self.plant, self.loop_cfg,
                                          self.spec)  # lanes (C, S); J, n_fail, f (C,)
        return Evaluation(X=X, theta=theta, f=_frozen(f), J=_frozen(J),
                          n_fail=_frozen(n_fail, np.int64), batch=batch)
