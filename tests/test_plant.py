"""Plant tests: hover equilibrium and free fall.

Expected values are analytic and computed here, never through a module helper. The contract tests
and the numerical tests (groups 1–8) follow under their banners.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.plant.disturbances import (
    draw_gust_phases, envelope, gust_force, mass_profile, midpoint_times, pulse,
)
from src.plant.dynamics import PlantBatch, advance_sample, derivatives, load_plant
from src.plant.sensors import DelayLine, draw_noise, n_delay_samples
from src.sim.rk4 import rk4_step

PLANT ={"g": 9.81, "tau_T": 0.05, "T_min": 0.0, "T_max": 36.772}  #: m0*g + 25 N
H = 1e-3  # s
MASSES = [1.20, 1.44]  # kg
TOL = 1e-9


def simulate(x0, thrust_command, mass, seconds):
    def f(_t, x):
        return derivatives(x, thrust_command, mass, 0.0, **PLANT)

    x = np.array(x0, dtype=float)
    for k in range(round(seconds / H)):
        x = rk4_step(f, k * H, x, H)
    return x


@pytest.mark.parametrize("mass", MASSES)
def test_hover_thrust_gives_zero_vertical_acceleration(mass):
    hover = mass * PLANT["g"]
    dx = derivatives(np.array([0.0, 0.0, hover]), hover, mass, 0.0, **PLANT)
    assert dx == pytest.approx(np.zeros(3), abs=1e-12)


@pytest.mark.parametrize("mass", MASSES)
def test_hover_is_held_for_one_second(mass):
    hover = mass * PLANT["g"]
    z, zdot, thrust = simulate([0.0, 0.0, hover], hover, mass, 1.0)
    assert abs(z) <= TOL
    assert abs(zdot) <= TOL
    assert abs(thrust - hover) <= TOL


@pytest.mark.parametrize("mass", MASSES)
@pytest.mark.parametrize(("z0", "v0"), [(0.0, 0.0), (2.0, 1.0)])
def test_free_fall_under_zero_thrust_follows_the_parabola(mass, z0, v0):
    # RK4 is exact on a quadratic, so only rounding is left. No ground: z may go negative.
    seconds = 1.0
    z, zdot, thrust = simulate([z0, v0, 0.0], 0.0, mass, seconds)
    assert z == pytest.approx(z0 + v0 * seconds - 0.5 * PLANT["g"] * seconds**2, abs=TOL)
    assert zdot == pytest.approx(v0 - PLANT["g"] * seconds, abs=TOL)
    assert abs(thrust) <= TOL


# --- Contract tests ----------------------------------------------

STEP = {**PLANT, "h": H}  # advance_sample's keyword arguments


def compose_substeps(x, thrust, mass, gust_sub):
    """One sample written out as explicit rk4_step calls on held inputs (A2, A3)."""
    x = np.array(x, dtype=float)
    n_sub = gust_sub.shape[-1]
    z = np.empty(x.shape[:-1] + (n_sub,))
    for s in range(n_sub):
        z[..., s] = x[..., 0]

        def f(_t, xx, gust=gust_sub[..., s]):
            return derivatives(xx, thrust, mass, gust, **PLANT)

        x = rk4_step(f, s * H, x, H)
    return x, z


def test_derivatives_broadcasts_scenario_arrays_over_candidates():
    # A1: C = 2 candidates and S = 3 scenarios, so a mass aligned with the wrong axis cannot pass.
    x = np.array([
        [[0.0, 0.5, 11.772], [1.0, -0.2, 20.0], [-2.0, 1.5, 5.0]],
        [[0.3, 0.0, 30.0], [0.0, 2.0, 0.0], [4.0, -1.0, 36.772]],
    ])
    mass = np.array([1.20, 1.44, 1.62])
    thrust = np.array([[15.0, 50.0, -3.0], [11.772, 36.0, 40.0]])  # inside, above, below the range
    gust = np.array([0.10, -0.25, 0.0])
    dx = derivatives(x, thrust, mass, gust, **PLANT)
    assert dx.shape == (2, 3, 3)
    for c in range(2):
        for s in range(3):
            _z, zdot, T = (float(v) for v in x[c, s])
            m, Tc, F = float(mass[s]), float(thrust[c, s]), float(gust[s])
            clipped = min(max(Tc, PLANT["T_min"]), PLANT["T_max"])
            z_ddot = (T - m * PLANT["g"] + F) / m
            expected = np.array([zdot, z_ddot, (clipped - T) / PLANT["tau_T"]])
            assert dx[c, s] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_advance_sample_equals_ten_explicit_rk4_steps():
    # A2: C = 2, S = 3, 10 substeps; the gust differs per scenario and per substep.
    x0 = np.array([
        [[0.0, 0.0, 11.772], [1.0, -0.5, 14.0], [-0.5, 2.0, 9.0]],
        [[0.2, 1.0, 20.0], [0.0, 0.3, 0.0], [3.0, -1.0, 36.772]],
    ])
    x_before = x0.copy()
    thrust = np.array([[13.0, 50.0, 8.0], [-2.0, 17.5, 30.0]])
    mass = np.array([1.20, 1.44, 1.08])
    gust_sub = np.linspace(-0.3, 0.4, 30).reshape(3, 10)
    x_next, z_sub, finite = advance_sample(x0, thrust, mass, gust_sub, **STEP)
    x_ref, z_ref = compose_substeps(x0, thrust, mass, gust_sub)
    assert np.array_equal(x0, x_before)  # never mutated
    assert x_next.shape == (2, 3, 3)
    assert z_sub.shape == (2, 3, 10)
    assert finite.shape == (2, 3)
    assert finite.all()
    np.testing.assert_allclose(x_next, x_ref, rtol=0, atol=1e-15)
    np.testing.assert_allclose(z_sub, z_ref, rtol=0, atol=1e-15)
    assert np.array_equal(z_sub[..., 0], x0[..., 0])  # z at the start of substep 0 is z_k


def test_advance_sample_freezes_inactive_and_non_finite_lanes():
    # A3: three lanes; lane 1 is inactive, lane 2 gets a NaN command.
    x0 = np.array([[[0.0, 1.0, 11.772], [1.0, 0.5, 12.0], [2.0, -1.0, 10.0]]])  # (C, S, 3)
    thrust = np.array([[15.0, 15.0, np.nan]])
    mass = np.array([1.20, 1.44, 1.20])
    gust_sub = np.full((3, 10), 0.05)
    active = np.array([[True, False, True]])
    x_next, _z_sub, finite = advance_sample(x0, thrust, mass, gust_sub, active=active, **STEP)
    assert finite.tolist() == [[True, True, False]]
    assert np.array_equal(x_next[0, 1], x0[0, 1])
    assert np.array_equal(x_next[0, 2], x0[0, 2])
    x_ref, _ = compose_substeps(x0[0, 0], 15.0, 1.20, gust_sub[0])
    assert not np.array_equal(x_next[0, 0], x0[0, 0])
    np.testing.assert_allclose(x_next[0, 0], x_ref, rtol=0, atol=1e-15)


GUST = {  # literals; kappa_w and t_c are scenario values, passed per call
    "m0": 1.2, "a": (0.30, 0.25, 0.20, 0.15), "f": (0.30, 0.80, 1.50, 2.50),
    "A_g": 0.35, "W_g": 0.60, "S_levels": (0.50, 0.65, 0.80), "S_switch": (8.0, 16.0),
}
T_S = 0.01  # s


@pytest.mark.parametrize(("kappa_w", "t_c", "expected"), [(0.25, 17.5, 0.321), (1.0, 20.5, 1.284)])
def test_gust_force_attains_the_bound_when_every_sine_peaks_on_the_pulse(kappa_w, t_c, expected):
    # A4: φ_i = (π/2 − 2π f_i t_c) mod 2π puts every sine at 1 at t = t_c, where S = 0.8 and the
    # pulse is A_g, so F = 1.2·κ_w·(0.8·0.9 + 0.35) = 1.284·κ_w N (the derived bound, attained).
    phases = np.array([(math.pi / 2 - 2 * math.pi * f * t_c) % (2 * math.pi) for f in GUST["f"]])
    F = gust_force(t_c, phases, kappa_w, t_c, **GUST)
    assert float(F) == pytest.approx(expected, rel=1e-12)


def test_gust_force_with_zero_phases_matches_the_sum_written_out():
    # A4: t = 1 s, φ = 0, κ_w = 1: S = 0.5 and the pulse (t_c = 17.5 s) is off.
    expected = 1.2 * 0.5 * sum(a * math.sin(2 * math.pi * f * 1.0)
                               for a, f in zip(GUST["a"], GUST["f"]))
    assert expected == pytest.approx(0.0285317, abs=1e-7)
    F = gust_force(1.0, np.zeros(4), 1.0, 17.5, **GUST)
    assert float(F) == pytest.approx(expected, rel=1e-12)


def test_envelope_is_right_continuous_at_the_switches():
    # A5: levels; the switch instant belongs to the later segment.
    t = np.array([7.9995, 8.0, 8.0005, 15.9995, 16.0, 16.0005])
    S = envelope(t, S_levels=GUST["S_levels"], S_switch=GUST["S_switch"])
    assert S.shape == (6,)
    assert S.tolist() == [0.5, 0.65, 0.65, 0.65, 0.8, 0.8]


def test_pulse_is_a_raised_cosine_of_full_width_W_g():
    # A6: A_g at the centre, A_g/2 at a quarter width (cos(π/2) = 0), 0 at the edges and beyond.
    t_c = 17.5
    t = t_c + np.array([0.0, -0.15, 0.15, -0.3, 0.3, -0.31, 0.31])
    w = pulse(t, t_c, A_g=GUST["A_g"], W_g=GUST["W_g"])
    assert w.shape == (7,)
    np.testing.assert_allclose(w[:3], [0.35, 0.175, 0.175], rtol=1e-12, atol=0)
    assert np.all(np.abs(w[3:5]) <= 1e-15)
    assert np.all(w[5:] == 0.0)


def test_mass_profile_rejects_a_drop_off_the_control_grid():
    # A7: 15.005 s is half a sample past 15 s.
    with pytest.raises(ValueError):
        mass_profile(2400, T_S, 1.62, 1.08, 15.005)


def test_draw_gust_phases_is_one_seeded_uniform_draw():
    # A8: test-only seed (not a manifest seed).
    phases = draw_gust_phases(np.random.default_rng(123))
    assert phases.shape == (4,)
    assert np.all((phases >= 0.0) & (phases < 2 * np.pi))
    assert np.array_equal(phases, draw_gust_phases(np.random.default_rng(123)))
    assert np.array_equal(phases, np.random.default_rng(123).uniform(0.0, 2 * np.pi, size=4))


@pytest.mark.parametrize(("d", "n_d"), [(0.04, 4), (0.08, 8)])
def test_n_delay_samples_counts_whole_samples(d, n_d):
    # A9:, d = 0.04 s and 0.08 s at T_s = 0.01 s.
    got = n_delay_samples(d, T_S)
    assert type(got) is int
    assert got == n_d


def test_n_delay_samples_rejects_a_fractional_delay():
    # A9: 0.045 s is 4.5 samples.
    with pytest.raises(ValueError):
        n_delay_samples(0.045, T_S)


def test_delay_line_holds_exactly_n_d_samples():
    # A10: the buffer is (n_d, *lanes), starts at z = 0, and n_d = 0 passes z through.
    lanes = (2, 3)
    z = np.arange(6.0).reshape(lanes) + 0.5
    line = DelayLine(4, lanes)
    assert line.buffer.shape == (4, 2, 3)
    assert not line.buffer.any()
    out = [line.push(z + j) for j in range(6)]
    for j in range(4):
        assert np.array_equal(out[j], np.zeros(lanes))
    assert np.array_equal(out[4], z)  # read before overwrite: z_0 comes back, not z_4
    assert np.array_equal(out[5], z + 1)
    passthrough = DelayLine(0, lanes)
    assert passthrough.buffer.shape == (0, 2, 3)
    assert np.array_equal(passthrough.push(z), z)


def test_draw_noise_is_one_scaled_standard_normal_draw():
    # A11: one call on the noise stream, compared with a twin generator of the same test-only seed.
    noise = draw_noise(np.random.default_rng(7), 0.015, 2400)
    assert noise.shape == (2400,)
    assert np.array_equal(noise, 0.015 * np.random.default_rng(7).standard_normal(2400))


PLANT_YAML = Path(__file__).resolve().parents[1] / "configs" / "plant.yaml"
SECTION_KEYS = {  # the schema, typed here
    "params": {"m0", "g", "tau_T", "T_min", "T_up_margin", "T_max", "c_drag"},
    "gust": {"a", "f", "A_g", "W_g", "S_levels", "S_switch", "pulse", "scaling", "phases"},
    "integrator": {"method", "input_hold"},
}


def test_plant_yaml_gives_every_value_a_unit_and_a_source():
    # A12: a walk of the raw YAML. T_s, h and T_h are absent: they live in loop.yaml.
    raw = yaml.safe_load(PLANT_YAML.read_text(encoding="utf-8"))
    assert set(raw) == {"version", "units", *SECTION_KEYS}
    assert raw["version"] == "plant_1"
    assert raw["units"] == "SI"
    for section, keys in SECTION_KEYS.items():
        assert set(raw[section]) == keys, section
        for key, leaf in raw[section].items():
            where = f"{section}.{key}"
            assert isinstance(leaf, dict) and set(leaf) == {"value", "unit", "source"}, where
            assert isinstance(leaf["unit"], str) and leaf["unit"].strip(), where
            assert isinstance(leaf["source"], str) and leaf["source"].strip(), where


def test_load_plant_reads_the_file_values():
    # A13: literals (PLANT and GUST above are typed from them).
    plant = load_plant(PLANT_YAML)
    assert plant.version == "plant_1"
    assert (plant.m0, plant.g, plant.tau_T, plant.T_min, plant.c_drag) == (1.2, 9.81, 0.05, 0.0, 0.0)
    assert abs(plant.T_max - (1.2 * 9.81 + 25.0)) <= 1e-12
    assert plant.feedforward == pytest.approx(11.772, abs=1e-12)
    assert plant.dynamics_kwargs() == PLANT
    assert plant.gust_kwargs() == GUST


@pytest.mark.parametrize("corrupt", [
    lambda doc: doc["params"]["tau_T"].pop("source"),
    lambda doc: doc["params"]["c_drag"].update(value=0.1),
    lambda doc: doc["params"]["T_max"].update(value=36.0),
], ids=["missing-source", "c_drag-0.1", "T_max-36.0"])
def test_load_plant_rejects_a_bad_file(tmp_path, corrupt):
    # A14: the same document re-dumped loads before the corruption, so the error is the corruption's.
    doc = yaml.safe_load(PLANT_YAML.read_text(encoding="utf-8"))
    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    assert load_plant(good).T_max == 36.772
    corrupt(doc)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        load_plant(bad)


N_SUB = 10  # substeps per sample: T_s/h


def test_plant_batch_equals_delay_line_and_advance_sample_composed():
    # A15: C = 2, S = 3, n_d = 2, 5 steps of toy arrays (test-only seed 11); some commands clip.
    C, S, K, n_d = 2, 3, 5, 2
    rng = np.random.default_rng(11)
    mass = np.array([[1.20] * K, [1.44] * K, [1.62, 1.62, 1.08, 1.08, 1.08]])
    gust = rng.uniform(-0.3, 0.3, size=(S, N_SUB * K))
    noise = 0.01 * rng.standard_normal((S, K))
    commands = rng.uniform(5.0, 42.0, size=(K, C, S))  # above T_max = 36.772 in some lanes
    pb = PlantBatch(load_plant(PLANT_YAML), mass=mass, gust=gust, noise=noise, n_d=n_d,
                    T_s=T_S, h=H, n_candidates=C)
    x = np.zeros((C, S, 3))
    x[..., 2] = 1.2 * 9.81  # T(0) = m0*g
    line = DelayLine(n_d, (C, S))
    for k in range(K):
        assert pb.k == k
        assert np.array_equal(pb.state(), x)
        y = pb.measure()
        y_ref = line.push(x[..., 0]) + noise[:, k]
        assert y.shape == (C, S)
        assert np.array_equal(y, y_ref)
        z_sub, finite = pb.apply(commands[k])
        x, z_ref, finite_ref = advance_sample(x, commands[k], mass[:, k],
                                              gust[:, N_SUB * k:N_SUB * (k + 1)], **STEP)
        assert z_sub.shape == (C, S, N_SUB)
        assert finite.shape == (C, S)
        assert np.array_equal(z_sub, z_ref)
        assert finite.all() and finite_ref.all()
    assert pb.k == K
    assert np.array_equal(pb.state(), x)
    assert not np.array_equal(x[..., 0], np.zeros((C, S)))  # the lanes moved


def test_plant_batch_rejects_bad_shapes_and_out_of_order_calls():
    # A16: a gust one substep short, a mass of the wrong shape, apply before measure.
    C, S, K = 2, 3, 4
    plant = load_plant(PLANT_YAML)
    good = {"mass": np.full((S, K), 1.2), "gust": np.zeros((S, N_SUB * K)), "noise": np.zeros((S, K))}
    kw = {"n_d": 2, "T_s": T_S, "h": H, "n_candidates": C}
    with pytest.raises(ValueError):
        PlantBatch(plant, **{**good, "gust": np.zeros((S, N_SUB * K - 1))}, **kw)
    with pytest.raises(ValueError):
        PlantBatch(plant, **{**good, "mass": np.full((S, K + 1), 1.2)}, **kw)
    with pytest.raises(ValueError):
        PlantBatch(plant, **{**good, "mass": np.full(S, 1.2)}, **kw)
    pb = PlantBatch(plant, **good, **kw)
    hover = np.full((C, S), 1.2 * 9.81)
    with pytest.raises(RuntimeError):
        pb.apply(hover)
    assert pb.k == 0
    pb.measure()
    with pytest.raises(RuntimeError):
        pb.measure()
    pb.apply(hover)
    assert pb.k == 1


# --- Numerical tests: groups 1–8 ----------

TMAX = 36.772  # N: m0*g + 25 N, typed here (not read from PLANT)
TAU = 0.05  # s: thrust-lag time constant


def lag_exact(T0, Tc, t):
    """Closed-form lag T(t) = u + (T0 − u)·e^(−t/τ), with u the clipped command."""
    u = min(max(Tc, 0.0), TMAX)
    return u + (T0 - u) * np.exp(-np.asarray(t, dtype=float) / TAU)


def trace(x0, Tc, mass, seconds, every, h=H):
    """States at t = j·every·h, j = 0…n/every: the loop of `simulate`, kept every `every` steps.

    `h` is the only addition to `simulate`'s signature (for group 2's halving). At the default h = H
    the last row equals simulate(x0, Tc, mass, seconds) bitwise, which group 1 asserts.
    """
    def f(_t, x):
        return derivatives(x, Tc, mass, 0.0, **PLANT)

    n = round(seconds / h)
    assert n % every == 0, (n, every)
    x = np.array(x0, dtype=float)
    rows = [x]
    for k in range(n):
        x = rk4_step(f, k * h, x, h)  # a new array each step, so the rows never alias
        if (k + 1) % every == 0:
            rows.append(x)
    return np.array(rows)


@pytest.mark.parametrize(("T0", "Tc", "table", "table_tol"), [
    (0.0, 20.0, (12.6424, 17.2933, 19.0043, 19.8652), 5e-5),
    (0.0, 50.0, (23.2443, 31.7955, 34.9412, 36.5242), 5e-5),  # u = 36.772: clipped above
    (10.0, -5.0, (3.678794, 1.353353, 0.497871, 0.067379), 5e-7),  # u = 0: clipped below
], ids=["A-inside", "B-above", "C-below"])
def test_thrust_lag_step_response_matches_the_closed_form(T0, Tc, table, table_tol):
    # group 1: x0 = (0, 0, T0), m = 1.2, no gust, h = 1 ms, 0.25 s. The table pins
    # lag_exact. Clipping after the lag would give 31.606 (B) and 0.518 (C) at 0.05 s.
    x0 = [0.0, 0.0, T0]
    states = trace(x0, Tc, 1.2, 0.25, 10)
    assert states.shape == (26, 3)
    assert np.array_equal(states[0], x0)
    assert np.array_equal(states[-1], simulate(x0, Tc, 1.2, 0.25))  # the trace is simulate's loop
    np.testing.assert_allclose(lag_exact(T0, Tc, [0.05, 0.10, 0.15, 0.25]), table,
                               rtol=0, atol=table_tol)
    t = np.arange(26) * T_S
    np.testing.assert_allclose(states[:, 2], lag_exact(T0, Tc, t), rtol=0, atol=1e-6)


def test_rk4_error_falls_sixteen_fold_per_step_halving():
    # group 2: m = 1.2, T0 = 0, Tc = 20, no gust, 0.30 s at h = 2, 1, 0.5 ms; max error over the 10 ms
    # sample instants. Fourth order gives 2**4 = 16; RK2 would give ≈ 4.
    m, Tc, g = 1.2, 20.0, PLANT["g"]
    A = Tc / m
    t = np.arange(31) * T_S
    rise = 1.0 - np.exp(-t / TAU)
    exact = np.stack([(A - g) * t**2 / 2 - A * TAU * (t - TAU * rise),
                      (A - g) * t - A * TAU * rise,
                      lag_exact(0.0, Tc, t)], axis=-1)  # (31, 3): z, ż, T
    err = {}
    for h, every in ((2e-3, 5), (1e-3, 10), (5e-4, 20)):
        states = trace([0.0, 0.0, 0.0], Tc, m, 0.30, every, h=h)
        assert states.shape == (31, 3)
        err[h] = np.abs(states - exact).max(axis=0)  # (3,): z, ż, T
    for coarse, fine in ((2e-3, 1e-3), (1e-3, 5e-4)):
        ratio = err[coarse] / err[fine]
        assert np.all((ratio >= 14.0) & (ratio <= 18.0)), ratio
    assert np.all(err[1e-3] < 1e-7), err[1e-3]  # measured: 2.1e-11, 4.2e-10, 1.0e-8


@pytest.mark.parametrize("Tc", [50.0, -5.0], ids=["above", "below"])
def test_thrust_clipping_does_not_move_with_the_true_mass(Tc):
    # group 3 (a, b): T0 = 10, 0.5 s at m = 1.20 and 1.62 (1.0 and 1.35·m0), every 1 ms substep kept.
    # The limits are constants, so the mass must not reach the T trace at all.
    x0 = [0.0, 0.0, 10.0]
    nominal = trace(x0, Tc, 1.20, 0.5, 1)
    heavy = trace(x0, Tc, 1.62, 0.5, 1)
    assert nominal.shape == heavy.shape == (501, 3)
    assert np.array_equal(nominal[:, 2], heavy[:, 2])
    assert not np.array_equal(nominal[:, 0], heavy[:, 0])  # the mass did act on z
    np.testing.assert_allclose(nominal[:, 2], lag_exact(10.0, Tc, np.arange(501) * H),
                               rtol=0, atol=1e-6)
    assert nominal[:, 2].min() >= 0.0
    assert nominal[:, 2].max() <= TMAX


def test_thrust_rate_is_the_same_at_every_mass():
    # group 3 (c): one state, five commands from below to above the range, three masses.
    commands = [-5.0, 0.0, 20.0, 36.772, 50.0]
    T = 12.0
    x = np.tile([0.3, -0.4, T], (5, 1))  # (5, 3)
    expected = np.array([(min(max(c, 0.0), TMAX) - T) / TAU for c in commands])
    dx = [derivatives(x, np.array(commands), m, 0.0, **PLANT) for m in (1.20, 1.44, 1.62)]
    assert dx[0].shape == (5, 3)
    assert np.array_equal(dx[1][:, 2], dx[0][:, 2])
    assert np.array_equal(dx[2][:, 2], dx[0][:, 2])
    assert not np.array_equal(dx[1][:, 1], dx[0][:, 1])  # the mass did act on z̈
    np.testing.assert_allclose(dx[0][:, 2], expected, rtol=1e-12, atol=1e-12)


# Free fall through the batch, the delay and the mass event (groups 4–6).

FREE_FALL_MASSES = (1.20, 1.62)  # kg: 1.0 and 1.35·m0; free-fall z does not depend on the mass


def still_air_batch(masses, K, *, T0, n_d=0, noise=None, C=2):
    """PlantBatch of C candidates × one constant-mass scenario per entry of `masses`, no gust.

    mass (S, K) and gust (S, 10·K) are built here; noise (S, K) defaults to zeros. T0 is passed
    through as given (None means the plant's default T(0) = m0·g).
    """
    S = len(masses)
    mass = np.repeat(np.asarray(masses, dtype=float)[:, None], K, axis=1)  # (S, K)
    noise = np.zeros((S, K)) if noise is None else noise
    return PlantBatch(load_plant(PLANT_YAML), mass=mass, gust=np.zeros((S, N_SUB * K)),
                      noise=noise, n_d=n_d, T_s=T_S, h=H, n_candidates=C, T0=T0)


def drive(pb, Tc, steps):
    """Run `steps` control steps of state → measure → apply, with the command Tc (C, S) held.

    Returns x (steps + 1, C, S, 3) and y (steps, C, S). x[k] is read BEFORE measure() at step k,
    so x[k, ..., 0] is z_k at t_k; x[steps] is the final state.
    """
    xs, ys = [], []
    for _ in range(steps):
        xs.append(pb.state())
        ys.append(pb.measure())
        _z_sub, finite = pb.apply(Tc)
        assert finite.all()
    xs.append(pb.state())
    return np.array(xs), np.array(ys)


def test_batch_free_fall_from_zero_thrust_is_the_exact_parabola():
    # group 4 (a): C = S = 2, 1 s, T0 = 0 and command 0, so dT = 0 exactly and the lag never acts:
    # z(1 s) = −g·t²/2 = −4.905 m in every lane, at both masses.
    pb = still_air_batch(FREE_FALL_MASSES, 100, T0=0.0)
    x, _ = drive(pb, np.zeros((2, 2)), 100)
    assert x.shape == (101, 2, 2, 3)
    assert pb.k == 100
    np.testing.assert_allclose(x[-1, ..., 0], -4.905, rtol=0, atol=1e-9)
    np.testing.assert_allclose(x[-1, ..., 1], -9.81, rtol=0, atol=1e-9)  # ż = −g·t
    assert np.abs(x[..., 2]).max() <= 1e-12  # T stays 0 at every sample


def test_batch_default_start_thrust_breaks_the_parabola():
    # group 4 (b), negative control: T0=None starts at T(0) = m0·g = 11.772 N, which decays as
    # 11.772·e^(−t/τ) and lifts z by (T0/m)·τ·(t − τ(1 − e^(−t/τ))): 0.465975 m at 1 s for m = 1.2,
    # so z(1 s) = −4.439025 m, not −4.905 m. This is why groups 4 (a) and 5 start from T0 = 0.
    pb = still_air_batch(FREE_FALL_MASSES, 100, T0=None)
    x, _ = drive(pb, np.zeros((2, 2)), 100)
    np.testing.assert_allclose(x[0, ..., 2], 11.772, rtol=0, atol=1e-12)
    lift = np.array([(11.772 / m) * TAU * (1.0 - TAU * (1.0 - math.exp(-1.0 / TAU)))
                     for m in FREE_FALL_MASSES])  # (S,) = (2,)
    assert abs(lift[0] - 0.465975) <= 1e-6
    z_end = x[-1, ..., 0]  # (C, S) = (2, 2)
    np.testing.assert_allclose(z_end[:, 0], -4.439025, rtol=0, atol=1e-6)  # m = 1.2, both candidates
    np.testing.assert_allclose(z_end, np.broadcast_to(-4.905 + lift, (2, 2)), rtol=0, atol=1e-6)
    assert np.all(np.abs(z_end + 4.905) > 0.1)


@pytest.mark.parametrize("n_d", [4, 8])
def test_delay_line_shifts_a_ramp_by_exactly_n_d_samples(n_d):
    # group 5 (a, b): z_k = k + 1 over 30 samples in a (2, 3) lane block; y_k = 0 while the buffer
    # fills (k < n_d), then k + 1 − n_d, bitwise and in every lane.
    lanes = (2, 3)
    line = DelayLine(n_d, lanes)
    for k in range(30):
        y = line.push(np.full(lanes, k + 1.0))
        assert y.shape == lanes
        assert np.array_equal(y, np.full(lanes, 0.0 if k < n_d else k + 1.0 - n_d)), k


@pytest.mark.parametrize("n_d", [4, 8])
def test_plant_batch_measures_z_exactly_n_d_samples_late(n_d):
    # group 5 (c, d): free fall from T0 = 0, so z_k = −g·(k·T_s)²/2 is nonzero for k ≥ 1 and distinct;
    # 20 steps, noise 0. The expected y comes from the plant's own z, recorded before measure().
    K = 20
    pb = still_air_batch(FREE_FALL_MASSES, K, T0=0.0, n_d=n_d)
    x, y = drive(pb, np.zeros((2, 2)), K)
    z = x[:K, ..., 0]  # (K, C, S) = (20, 2, 2): z_k at t_k
    assert y.shape == z.shape == (K, 2, 2)
    parabola = -0.5 * 9.81 * (np.arange(K) * T_S) ** 2  # (K,)
    np.testing.assert_allclose(z, np.broadcast_to(parabola[:, None, None], z.shape),
                               rtol=0, atol=1e-9)  # x[k] really is the state at t_k
    assert np.all(np.diff(z, axis=0) < 0)  # every z_k distinct, so a shift by one would show
    assert np.array_equal(y[:n_d], np.zeros((n_d, 2, 2)))
    assert np.array_equal(y[n_d:], z[:K - n_d])  # y_k == z_{k−n_d}, bitwise


def test_plant_batch_adds_the_noise_after_the_delay():
    # group 5 (e): σ = 0.015 m (test-only seed 7) and n_d = 4. y_k − z_{k−4} is noise[:, k], not
    # noise[:, k − 4], so the delay line holds noise-free z.
    K, n_d = 20, 4
    noise = 0.015 * np.random.default_rng(7).standard_normal((2, K))  # (S, K)
    pb = still_air_batch(FREE_FALL_MASSES, K, T0=0.0, n_d=n_d, noise=noise)
    x, y = drive(pb, np.zeros((2, 2)), K)
    z = x[:K, ..., 0]  # (K, C, S)
    delayed = np.zeros_like(z)
    delayed[n_d:] = z[:K - n_d]  # z_{k−n_d}, with z_j = 0 for j < 0
    expected = np.broadcast_to(noise.T[:, None, :], (K, 2, 2))  # noise[s, k] in lane (c, s)
    np.testing.assert_allclose(y - delayed, expected, rtol=0, atol=1e-15)


def test_mass_profile_drops_at_exactly_the_event_sample():
    # group 6 (a): t_drop = 15 s at T_s = 0.01 s is sample 1500, so 0…1499 hold 1.62 kg and 1500…2399
    # hold 1.08 kg, with exactly one change.
    mass = mass_profile(2400, T_S, 1.62, 1.08, 15.0)
    assert mass.shape == (2400,)
    assert np.all(mass[:1500] == 1.62)
    assert np.all(mass[1500:] == 1.08)
    assert np.count_nonzero(np.diff(mass)) == 1
    assert (np.flatnonzero(np.diff(mass)) + 1).tolist() == [1500]  # first sample at the new mass


def test_mass_event_acts_from_the_event_sample_with_no_impulse():
    # group 6 (b): hover at 1.62 kg with T = Tc = 1.62·g, so dT = 0. Sample 1499 (old mass) holds x;
    # sample 1500 (new mass) accelerates at (1.62 − 1.08)·g/1.08 = 4.905 m/s² for
    # 0.01 s: ż = 0.04905 m/s and z = 4.905·0.01²/2 = 2.4525e-4 m.
    mass = mass_profile(2400, T_S, 1.62, 1.08, 15.0)
    hover = 1.62 * 9.81
    x0 = np.array([[0.0, 0.0, hover]])  # (1, 3): one lane
    gust = np.zeros((1, N_SUB))  # (1, 10)
    x1, _, finite = advance_sample(x0, hover, mass[1499], gust, **STEP)
    assert finite.all()
    np.testing.assert_allclose(x1, x0, rtol=0, atol=1e-12)  # z = 0, ż = 0 at the event
    x2, z_sub, finite = advance_sample(x1, hover, mass[1500], gust, **STEP)
    assert finite.all()
    assert x2.shape == (1, 3) and z_sub.shape == (1, N_SUB)
    assert abs(x2[0, 1] - 0.04905) <= 1e-12
    assert abs(x2[0, 0] - 2.4525e-4) <= 1e-12
    assert x2[0, 2] == hover  # the mass never reaches the thrust
    # No release impulse: the event sample starts where the last one ended, and z grows from rest
    # as 4.905·t²/2 substep by substep (an impulse Δż would add Δż·t).
    assert z_sub[0, 0] == x1[0, 0]
    np.testing.assert_allclose(z_sub[0], 0.5 * 4.905 * (np.arange(N_SUB) * H) ** 2,
                               rtol=0, atol=1e-12)


# Step halving and the gust bound (groups 7 and 8).


def sampled_run(x0, commands, mass, phases, kappa_w, t_c, h):
    """Open-loop run of len(commands) control samples through advance_sample, at substep h.

    commands and mass are (K,), held per sample (ZOH). The gust is regenerated at h on the
    midpoints (i + ½)·h, so each sample gets n_sub = T_s/h values (10 at 1 ms, 20 at 0.5 ms).
    Returns z at the start of every substep (K·n_sub,) and the states at the sample instants
    (K + 1, 3).
    """
    K = len(commands)
    n_sub = round(T_S / h)
    gust = gust_force(midpoint_times(K * n_sub, h), phases, kappa_w, t_c, **GUST)  # (K·n_sub,)
    x = np.array(x0, dtype=float).reshape(1, 1, 3)  # (C, S, 3) = (1, 1, 3)
    z, states = [], [x[0, 0]]
    for k in range(K):
        x, z_sub, finite = advance_sample(x, commands[k], mass[k],
                                          gust[None, k * n_sub:(k + 1) * n_sub],  # (1, n_sub)
                                          h=h, t0=k * T_S, **PLANT)
        assert finite.all()
        z.append(z_sub[0, 0])  # (n_sub,)
        states.append(x[0, 0])  # (3,)
    return np.concatenate(z), np.array(states)


@pytest.fixture(scope="module")
def halving_runs():
    """group 7 (a, c): the 2 s open-loop run at h = 1 ms and 0.5 ms.

    x0 = (0, 0, 11.772), mass 1.44 → 1.08 kg at 1 s, Tc_k = 11.772 + 3·sin(2π·1.3·k·0.01) (inside
    [0, 36.772], so never clipped), gust phases (0.4, 1.9, 3.3, 5.1), κ_w = 1, t_c = 1.5 s.
    Returns {h: (z on the 1 ms grid (2000,), final state (3,))}; the 0.5 ms run keeps every
    second substep.
    """
    K = 200
    commands = 11.772 + 3.0 * np.sin(2 * np.pi * 1.3 * np.arange(K) * 0.01)  # (200,)
    mass = mass_profile(K, T_S, 1.44, 1.08, 1.0)  # (200,)
    phases = np.array([0.4, 1.9, 3.3, 5.1])
    runs = {}
    for h in (1e-3, 5e-4):
        z, states = sampled_run([0.0, 0.0, 11.772], commands, mass, phases, 1.0, 1.5, h)
        runs[h] = (z[::round(1e-3 / h)], states[-1])
    return runs


def test_open_loop_itae_changes_by_less_than_a_tenth_of_a_percent_when_h_halves(halving_runs):
    # group 7 (a): ITAE with r = 0 by the rectangle rule on the 1 ms grid, Σ (i/1000)·|z_i|·1e-3.
    # Measured: 1.614910763 and 1.614910736, a change of 1.7e-8; the bound is 1e-3.
    t = np.arange(2000) / 1000  # (2000,)
    itae = {h: np.sum(t * np.abs(z)) * 1e-3 for h, (z, _x) in halving_runs.items()}
    assert itae[1e-3] > 0.1  # not trivially zero
    change = abs(itae[5e-4] - itae[1e-3]) / itae[1e-3]
    assert change < 1e-3, change


def test_gust_hold_error_falls_four_fold_per_step_halving():
    # group 7 (b): hover at m = 1.44 with T0 = Tc = 1.44·g (dT = 0), phases 0, κ_w = 1, 0–1 s (S = 0.5;
    # the pulse at 1.5 ± 0.3 s is outside). z̈ = c·Σ a_i·sin(2π f_i t), c = m0·κ_w·S/m. The
    # midpoint hold is second order: measured: a ratio of 4.00 and errors 1.06e-7 and 2.65e-8;
    # a gust held at each substep's left edge gives 2.00 and 6.4e-5, and fails.
    m = 1.44
    hover = m * 9.81
    c = 1.2 * 1.0 * 0.5 / m
    a = np.array([0.30, 0.25, 0.20, 0.15])[:, None]  # (4, 1), Liu's a_i
    w = 2 * np.pi * np.array([0.30, 0.80, 1.50, 2.50])[:, None]  # (4, 1), 2π·f_i
    t = np.arange(101) * T_S  # (101,): the sample instants of 0–1 s
    exact = np.stack([c * np.sum(a * (t - np.sin(w * t) / w) / w, axis=0),
                      c * np.sum(a * (1.0 - np.cos(w * t)) / w, axis=0)], axis=-1)  # (101, 2)
    err = {}
    for h in (1e-3, 5e-4):
        _z, states = sampled_run([0.0, 0.0, hover], np.full(100, hover), np.full(100, m),
                                 np.zeros(4), 1.0, 1.5, h)
        assert states.shape == (101, 3)
        assert np.all(states[:, 2] == hover)  # dT = 0 exactly: only the gust moves the state
        err[h] = np.abs(states[:, :2] - exact).max(axis=0)  # (2,): z, ż
    ratio = err[1e-3] / err[5e-4]
    assert np.all((ratio >= 3.6) & (ratio <= 4.4)), ratio
    assert np.all(err[1e-3] < 1e-6), err[1e-3]


def test_open_loop_state_agrees_across_the_step_halving(halving_runs):
    # group 7 (c): the 0.5 ms and 1 ms runs of (a) agree to 1e-6 m in z on the 1 ms grid and at the
    # final state. A weaker, direct form of (a).
    (z_1ms, x_1ms), (z_half, x_half) = halving_runs[1e-3], halving_runs[5e-4]
    assert z_1ms.shape == z_half.shape == (2000,)
    assert np.abs(z_half - z_1ms).max() <= 1e-6
    assert abs(x_half[0] - x_1ms[0]) <= 1e-6


@pytest.mark.parametrize("kappa_w", [0.25, 0.5, 1.0])
def test_gust_force_stays_inside_its_derived_bound(kappa_w):
    # group 8: 12 test-only seeds (101–112, not seeds of any scenario set) × t_c ∈ {17.5, 20.5} s,
    # the full 24 s on the 24,000 midpoints. |F| <= m0·κ_w·(0.8·Σa_i + A_g) = 1.284·κ_w N in each
    # realisation; the largest peak is at least 0.3·κ_w N, so the check is not vacuous.
    t = midpoint_times(24000, H)  # (24000,)
    peaks = []
    for seed in range(101, 113):
        phases = draw_gust_phases(np.random.default_rng(seed))  # (4,)
        for t_c in (17.5, 20.5):
            F = gust_force(t, phases, kappa_w, t_c, **GUST)
            assert F.shape == (24000,)
            peak = float(np.abs(F).max())
            assert peak <= 1.284 * kappa_w + 1e-12, (seed, t_c, peak)
            peaks.append(peak)
    assert len(peaks) == 24
    assert max(peaks) >= 0.3 * kappa_w, peaks
