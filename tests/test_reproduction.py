"""Checks that tie the repository together: configs, scenario sets, frozen sets, the fuzzy surfaces,
the optimiser loop on a toy, and a few test runs compared with the stored run table.

Run from the repository root. The last test simulates six 24 s runs (well under a minute).
"""

from __future__ import annotations

import csv
import dataclasses
import types
from pathlib import Path

import numpy as np
import pytest

from src.controllers.fuzzy.engine import core_values, evaluate
from src.controllers.fuzzy.io import load_system
from src.evaluation.test_runs import COLUMNS, evaluate as evaluate_runs, load_feedforward, load_told
from src.io.config import frozen_text, load_frozen
from src.io.hashing import read_sums, sha256_file
from src.scenarios.manifest import TEST_SET, TUNING_SET, load_listed_manifest
from src.tuning.harness import load_restart, run_restart, save_restart
from src.tuning.tuning import ARMS, MarginTerm, build_groups, load_frozen_dir, load_inputs, mass_delay_pairs, margin_values, theta_of

FROZEN_DIR = "configs/frozen"
STORED = Path("results/test_metrics.csv")
REPRESENTATIVES = {"pid": 9004, "mamdani": 9005, "tsk": 9001}


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


@pytest.fixture(scope="module")
def frozen():
    return load_frozen_dir(FROZEN_DIR)


# --- Configs and scenario sets --------------------------------------------------------------------------


def test_the_tuning_file_names_the_files_as_they_are(inputs):
    # load_inputs has already compared each file with the hash configs/tuning.yaml holds
    assert set(inputs.arms) == set(ARMS)
    assert (inputs.tuning.N, inputs.tuning.R, inputs.tuning.restart_seeds) == (2016, 5, (9001, 9002, 9003, 9004, 9005))
    assert inputs.tuning.options["popsize"] == 8 and inputs.tuning.N % 8 == 0
    assert (inputs.loop_cfg.T_s, inputs.loop_cfg.h, inputs.loop_cfg.T_h) == (0.01, 0.001, 24.0)
    assert (inputs.cost.lambda_V, inputs.cost.V_ref, inputs.cost.fail_penalty, inputs.cost.error_threshold) == (0.1, 50.0, 100.0, 10.0)


def test_the_margin_term_is_zero_at_the_target_and_bounded(inputs):
    margin = inputs.setup.margin
    assert margin == MarginTerm(target_deg=30.0, weight=5.0, floor_deg=-180.0)
    assert margin.bound == 35.0  # 5*(30 + 180)/30, below half the failure penalty
    got = margin.penalty(np.array([30.0, 45.0, 0.0, -180.0, -1e9, -np.inf]))
    assert got.tolist() == [0.0, 0.0, 5.0, 35.0, 35.0, 35.0]


def test_the_two_scenario_sets_share_nothing():
    tuning, test = load_listed_manifest(TUNING_SET), load_listed_manifest(TEST_SET)
    assert [s.seed for s in tuning.scenarios] == list(range(3001, 3025))
    assert [s.seed for s in test.scenarios] == list(range(8001, 8301))
    cells = [s.cell for s in test.scenarios]
    assert len(set(cells)) == 6 and all(cells.count(cell) == 50 for cell in set(cells))
    assert not {s.seed for s in tuning.scenarios} & {s.seed for s in test.scenarios}
    assert not {s.ref_name for s in tuning.scenarios} & {s.ref_name for s in test.scenarios}
    assert not {s.id for s in tuning.scenarios} & {s.id for s in test.scenarios}
    for field in ("m_before", "d", "sigma", "kappa_w", "t_c"):  # masses, delay, noise and gust values differ too
        assert not {getattr(s, field) for s in tuning.scenarios} & {getattr(s, field) for s in test.scenarios}, field
    assert all(s.t_drop is None for s in tuning.scenarios)  # the payload release is only in the test set
    assert sum(s.t_drop is not None for s in test.scenarios) == 100


def test_the_margin_term_reads_only_the_tuning_sets_pairs(inputs):
    tuning = load_listed_manifest(TUNING_SET)
    pairs = {(s.m_before, s.d) for s in tuning.scenarios}
    assert pairs == {(m, d) for m in (1.02, 1.68) for d in (0.04, 0.06, 0.10)}
    # the same pairs through the code path the cost uses, without building any array
    groups = [types.SimpleNamespace(d=d, scenarios=[s for s in tuning.scenarios if s.d == d]) for d in (0.04, 0.06, 0.10)]
    assert set(mass_delay_pairs(groups)) == pairs


def test_the_told_payload_factors_follow_their_rule():
    test = load_listed_manifest(TEST_SET)
    told, spec = load_told(), load_feedforward()
    drops = [s for s in test.scenarios if s.t_drop is not None]
    assert set(told) == {s.id for s in drops}
    for s in drops:
        expected = float(np.random.default_rng([s.seed, 4]).uniform(spec.factor_low, spec.factor_high))
        assert told[s.id] == expected, s.id
    assert (spec.w, spec.factor_low, spec.factor_high) == (3.0, 0.8, 1.2)


# --- Frozen parameter sets ------------------------------------------------------------------------------


def test_the_frozen_folder_holds_fifteen_sets_and_their_representatives(frozen, inputs):
    assert {arm: sorted(sets) for arm, sets in frozen["sets"].items()} == {arm: [9001, 9002, 9003, 9004, 9005] for arm in ARMS}
    assert frozen["representatives"] == REPRESENTATIVES
    for arm in ARMS:
        f = {seed: held.tuning["f"] for seed, held in frozen["sets"][arm].items()}
        assert min(f, key=lambda seed: (f[seed], seed)) == REPRESENTATIVES[arm]  # the lowest f, then the lower seed
        for held in frozen["sets"][arm].values():
            assert held.tuning["n_fail"] == 0 and held.tuning["f"] == held.tuning["J"]
            assert held.tuning["N"] == inputs.tuning.N
            assert held.provenance["arm_sha256"] == inputs.arms[arm].source_sha256
            assert held.provenance["tuning_sha256"] == inputs.setup.sha256
            theta = theta_of(held, inputs.arms[arm])
            assert np.all(theta >= inputs.arms[arm].lower * (1 - 1e-12)) and np.all(theta <= inputs.arms[arm].upper * (1 + 1e-12))


def test_a_frozen_file_is_what_the_writer_writes(frozen):
    for arm in ARMS:
        held = frozen["sets"][arm][REPRESENTATIVES[arm]]
        path = Path(FROZEN_DIR) / f"{arm}_{held.restart_seed}.yaml"
        text = frozen_text(arm=held.arm, restart_seed=held.restart_seed, params=held.params, x=held.x, bounds=held.bounds,
                           tuning=held.tuning, provenance=held.provenance)
        assert text == path.read_text(encoding="utf-8")
        assert load_frozen(path).sha256 == read_sums(Path(FROZEN_DIR) / "SHA256SUMS")[path.as_posix()] == sha256_file(path)


def test_every_representative_keeps_the_target_phase_margin(frozen, inputs):
    tuning = load_listed_manifest(TUNING_SET)
    pairs = sorted({(s.m_before, s.d) for s in tuning.scenarios})
    for arm in ARMS:
        theta = theta_of(frozen["sets"][arm][REPRESENTATIVES[arm]], inputs.arms[arm])
        pm_min = margin_values(arm, theta, pairs, inputs.plant, inputs.loop_cfg)
        assert pm_min.shape == (1,) and np.isfinite(pm_min[0])
        assert inputs.setup.margin.penalty(pm_min)[0] <= 1e-6, (arm, float(pm_min[0]))  # at or above 30 degrees


# --- The two fuzzy surfaces -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mamdani_pdi", "tsk_pdi"])
def test_a_fuzzy_surface_is_zero_at_the_origin_and_odd(name):
    system = load_system(f"configs/controllers/{name}.yaml")
    assert abs(float(evaluate(system, np.zeros(1), np.zeros(1))[0])) <= 1e-12
    grid = np.linspace(-1.0, 1.0, 41)
    e, d = np.meshgrid(grid, grid, indexing="ij")  # (41, 41)
    surface = evaluate(system, e, d)
    assert np.max(np.abs(surface + evaluate(system, -e, -d))) <= 1e-9  # Φ(−e, −ė) = −Φ(e, ė)
    assert np.max(np.abs(surface)) <= 1.0 + 1e-9
    assert surface[-1, -1] > 0.9 and surface[0, 0] < -0.9  # a large positive error asks for more thrust


def test_the_tsk_equals_the_mamdani_at_the_cores_and_the_file_is_current():
    mamdani, tsk = load_system("configs/controllers/mamdani_pdi.yaml"), load_system("configs/controllers/tsk_pdi.yaml")
    M = core_values(mamdani)  # (5, 5)
    P = mamdani.in_lcr[:, 1]  # (5,) the cores
    assert np.max(np.abs(evaluate(tsk, P[:, None], P[None, :]) - M)) <= 1e-9
    from scripts import derive_tsk_consequents

    assert derive_tsk_consequents.main(["--check"]) == 0


# --- The optimiser loop, on a toy -----------------------------------------------------------------------


class _Toy:
    """f(x) = Σ(x_i − 0.3)² on [0, 1]^n: counts every candidate it is given. No plant, no scenario."""

    def __init__(self):
        self.n_evals = 0

    def __call__(self, X):
        X = np.array(X, dtype=np.float64)  # (λ, n)
        self.n_evals += X.shape[0]
        f = ((X - 0.3) ** 2).sum(axis=1)  # (λ,)
        return types.SimpleNamespace(theta=X.copy(), f=f, J=f.copy(), n_fail=np.zeros(X.shape[0], dtype=np.int64))


def test_a_restart_runs_its_budget_repeats_and_reads_back(inputs, tmp_path):
    first = run_restart(_Toy(), 5, seed=7, n_evals=160, spec=inputs.tuning, label="toy")
    again = run_restart(_Toy(), 5, seed=7, n_evals=160, spec=inputs.tuning, label="toy")
    assert (first.n_evals, first.lam, first.X.shape) == (160, 8, (160, 5))
    assert np.array_equal(first.X, again.X) and first.f_best == again.f_best  # the seed fixes the whole run
    assert first.f_best == first.f.min() == first.f[first.i_best] and first.f_best < first.f[:8].min()
    assert np.all((first.X >= 0.0) & (first.X <= 1.0))
    save_restart(first, tmp_path / "toy_7.npz")
    back = load_restart(tmp_path / "toy_7.npz")
    assert np.array_equal(back.X, first.X) and back.i_best == first.i_best and back.seed == 7


# --- A few test runs against the stored run table -------------------------------------------------------


def test_six_runs_give_the_stored_rows(frozen, inputs):
    test = load_listed_manifest(TEST_SET)
    chosen = ("F-L-R_E1-01", "F-D-R_E1-01")  # one without and one with a payload release
    subset = dataclasses.replace(test, scenarios=tuple(s for s in test.scenarios if s.id in chosen))
    thetas = {arm: theta_of(frozen["sets"][arm][REPRESENTATIVES[arm]], inputs.arms[arm]) for arm in ARMS}
    seeds = {arm: [REPRESENTATIVES[arm]] for arm in ARMS}
    result = evaluate_runs(inputs.arms, thetas, seeds, REPRESENTATIVES, subset, inputs.plant, inputs.loop_cfg,
                           spec=load_feedforward(), told=load_told(), fail_threshold=inputs.cost.error_threshold)
    assert (result["lanes"], result["failed"], len(result["rows"])) == (6, 0, 6)
    with open(STORED, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        assert tuple(next(reader)) == COLUMNS
        stored = {(row[0], row[1], row[3]): row for row in reader}
    assert len(stored) == 4500
    text_columns = {"arm", "seed", "representative", "id", "cell", "scenario_seed", "failed", "t_fail"}
    for row in result["rows"]:
        held = stored[(row[0], row[1], row[3])]
        for name, got, expected in zip(COLUMNS, row, held):
            if name in text_columns or expected == "":
                assert got == expected, (row[0], row[3], name)
            else:  # the same number; the full bit-for-bit comparison is scripts/run_test.py --compare
                assert float(got) == pytest.approx(float(expected), rel=1e-9, abs=1e-12), (row[0], row[3], name)


def test_build_groups_gives_one_group_per_delay(inputs):
    test = load_listed_manifest(TEST_SET)
    subset = dataclasses.replace(test, scenarios=test.scenarios[:2])
    groups = build_groups(subset, inputs.plant, inputs.loop_cfg)
    assert [group.d for group in groups] == [0.08] and groups[0].ids == ("F-L-R_E1-01", "F-L-R_E1-02")
    assert groups[0].exo.r.shape == (2, inputs.loop_cfg.K)
