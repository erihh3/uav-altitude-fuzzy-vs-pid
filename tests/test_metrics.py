"""Metric checks on systems with known analytic step responses.

The trajectories are synthetic arrays, so these tests involve no plant, scenario or seed. Expected
values are analytic and computed here, never through a module helper.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation.metrics import (
    command_activity,
    event_relative_iae,
    event_relative_itae,
    occupancy_counts,
    peak_error,
    recovery_time,
    rms_thrust_deviation,
    saturation_share,
    settling_time,
    step_overshoot,
)

H = 1e-3  # s
T_H = 24.0  # s
TAU = 0.5  # s
T = np.arange(round(T_H / H)) / 1000  # exact at the event times, unlike k * 0.001


def first_order(step_time=0.0, delta_r=1.0):
    """Return (r, z) for z rising to delta_r as 1 − e^(−s/τ) after a step at step_time."""
    s = T - step_time
    after = T >= step_time
    r = np.where(after, delta_r, 0.0)
    z = np.where(after, delta_r * (1.0 - np.exp(-s / TAU)), 0.0)
    return r, z


def second_order(r_before, r_after, sigma=1.0, omega=math.pi):
    """Return (r, z) for the textbook underdamped step, whose peak is at s = π/ω."""
    decay = np.exp(-sigma * T) * (np.cos(omega * T) + (sigma / omega) * np.sin(omega * T))
    z = r_after + (r_before - r_after) * decay
    return np.full_like(T, r_after), z


@pytest.mark.parametrize("step_time", [0.0, 2.0])
def test_itae_matches_the_first_order_closed_form(step_time):
    # ∫₀ᴸ s·e^(−s/τ) ds = τ²·[1 − e^(−L/τ)·(1 + L/τ)]
    length = T_H - step_time
    expected = TAU**2 * (1.0 - math.exp(-length / TAU) * (1.0 + length / TAU))
    r, z = first_order(step_time)
    events = [step_time] if step_time > 0.0 else []
    assert event_relative_itae(T, r, z, events) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("step_time", [0.0, 2.0])
def test_iae_matches_the_first_order_closed_form(step_time):
    # The rectangle rule gives τ ± h/2 here, hence the tolerance of 2·h/2.
    length = T_H - step_time
    expected = TAU * (1.0 - math.exp(-length / TAU))
    r, z = first_order(step_time)
    events = [step_time] if step_time > 0.0 else []
    assert event_relative_iae(T, r, z, events) == pytest.approx(expected, abs=H)


@pytest.mark.parametrize(
    ("events", "expected"),
    [([2.0, 10.0], 132.0), ([2.0, 10.0, 15.0], 87.0)],
    ids=["E-L and E-H events", "E-D events"],
)
def test_itae_time_weight_restarts_at_every_event(events, expected):
    # a constant 1 m error, Σ L²/2 over the segments. A single step can't catch a
    # weight that fails to restart. The rectangle rule shifts the sum by h/2·T_H = 0.012.
    r, z = np.zeros_like(T), -np.ones_like(T)
    assert event_relative_itae(T, r, z, events) == pytest.approx(expected, abs=0.02)


def test_iae_has_no_time_weight():
    r, z = np.zeros_like(T), -np.ones_like(T)
    assert event_relative_iae(T, r, z, [2.0, 10.0, 15.0]) == pytest.approx(T_H, abs=2 * H)


def test_first_order_response_has_no_overshoot():
    _, z = first_order()
    assert step_overshoot(T, z, 0.0, 1.0, 0.0, T_H) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(("r_before", "r_after"), [(0.0, 1.0), (3.0, 1.0)], ids=["up", "down"])
def test_underdamped_overshoot_matches_the_closed_form(r_before, r_after):
    # A first-order response can't show overshoot: a metric stuck at zero would pass the test above.
    sigma, omega = 1.0, math.pi
    _, z = second_order(r_before, r_after, sigma, omega)
    expected = 100.0 * math.exp(-sigma * math.pi / omega)
    assert step_overshoot(T, z, r_before, r_after, 0.0, T_H) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("delta_r", "expected"),
    [(1.0, TAU * math.log(50.0)), (3.0, TAU * math.log(50.0)), (0.5, TAU * math.log(25.0))],
    ids=["band 2 percent", "band scales with the step", "band floor 0.02 m"],
)
def test_settling_time_matches_the_first_order_closed_form(delta_r, expected):
    # |z − r| = |Δr|·e^(−t/τ) leaves the band max(0.02·|Δr|, 0.02 m) for the last time here.
    _, z = first_order(delta_r=delta_r)
    assert settling_time(T, z, 0.0, delta_r, 0.0, T_H) == pytest.approx(expected, abs=2 * H)


def test_settling_time_is_censored_at_the_segment_length():
    z = np.zeros_like(T)
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0) == pytest.approx(8.0, abs=2 * H)


def test_settling_time_ignores_samples_after_the_segment():
    _, z = first_order(step_time=2.0)
    z = np.where(T >= 10.0, 5.0, z)
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0) == pytest.approx(TAU * math.log(50.0), abs=2 * H)


# --- Censoring and command activity: tests M1–M8

N = T.size  # 24,000 substeps of 1 ms
I_FAIL = 12000  # a failure at t = 12 s


def test_m1_itae_censoring_counts_e_fail_to_the_horizon():
    # No events, zero error, failure at 12 s: 10·h²·Σ_{i=12000}^{23999} i. The closed form
    # 10·(24² − 12²)/2 = 2160 minus the rectangle offset 0.06 gives 2159.94.
    zeros = np.zeros_like(T)
    expected = 10.0 * H**2 * sum(range(I_FAIL, N))
    assert expected == pytest.approx(2159.94, abs=1e-9)
    assert event_relative_itae(T, zeros, zeros, [], i_fail=I_FAIL) == pytest.approx(expected, abs=0.1)


def test_m2_samples_after_i_fail_are_never_read():
    zeros = np.zeros_like(T)
    z_nan = zeros.copy()
    z_nan[I_FAIL:] = np.nan
    result = event_relative_itae(T, zeros, z_nan, [], i_fail=I_FAIL)
    assert np.isfinite(result)
    assert result == event_relative_itae(T, zeros, zeros, [], i_fail=I_FAIL)
    assert result == pytest.approx(2159.94, abs=0.1)


def test_m3_iae_censoring_has_no_time_weight():
    zeros = np.zeros_like(T)
    assert event_relative_iae(T, zeros, zeros, [], i_fail=I_FAIL) == pytest.approx(10.0 * 12.0, abs=1e-6)


def test_m4_leading_axes_match_the_one_dimensional_call_bitwise():
    r, z_step = first_order(step_time=2.0)
    z_nan = np.zeros_like(T)
    z_nan[5000:] = np.nan
    z = np.stack([z_step, np.zeros_like(T), z_nan])  # (3, N); r (N,) broadcasts
    i_fail = np.array([N, I_FAIL, 5000])  # (3,): no failure, a failure at 12 s, one at 5 s
    events = [2.0, 10.0]
    for metric in (event_relative_itae, event_relative_iae):
        rows = metric(T, r, z, events, i_fail=i_fail)
        assert rows.shape == (3,)
        for k in range(3):
            assert rows[k] == metric(T, r, z[k], events, i_fail=int(i_fail[k]))


def test_m5_command_activity_over_the_full_horizon():
    # T_c alternates 10/12 N over K = 2400 steps: 2399 jumps of 2 N in 24 s.
    t_c = np.where(np.arange(2400) % 2 == 0, 10.0, 12.0)
    assert command_activity(t_c, 24.0, 2400) == pytest.approx(2.0 * 2399 / 24.0, rel=1e-12)
    assert 2.0 * 2399 / 24.0 == pytest.approx(199.91667, abs=1e-5)


def test_m6_command_activity_ignores_steps_from_k_end_on():
    # a run that failed after 12 s: 1199 jumps of 2 N in t_sim = 12 s.
    t_c = np.where(np.arange(2400) % 2 == 0, 10.0, 12.0)
    v = command_activity(t_c, 12.0, 1200)
    assert v == pytest.approx(2.0 * 1199 / 12.0, rel=1e-12)
    assert 2.0 * 1199 / 12.0 == pytest.approx(199.8333, abs=1e-4)
    for junk in (1e6, np.nan):
        changed = t_c.copy()
        changed[1200:] = junk
        assert command_activity(changed, 12.0, 1200) == v


def test_m7_constant_command_has_no_activity():
    assert command_activity(np.full(2400, 11.772), 24.0, 2400) == 0.0


def test_m8_i_fail_equal_to_n_is_no_failure_bitwise():
    r, z = first_order(step_time=2.0)
    for metric in (event_relative_itae, event_relative_iae):
        assert metric(T, r, z, [2.0], i_fail=N) == metric(T, r, z, [2.0])


# --- Per-run metrics of the run table: tests N1–N7 -------
# Failed runs: the time metrics and the peak error read the censored error; the overshoot
# reads only the samples before i_fail; the command metrics read the steps k < k_end.


def test_n1_settling_time_with_a_failure():
    # A first-order step at 2 s on the segment [2, 10) s. A failure at 6 s, inside the segment, puts
    # the 10 m censored error on its last sample: the segment length. i_fail = N is no failure.
    _, z = first_order(step_time=2.0)
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=6000) == pytest.approx(8.0, abs=2 * H)
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=N) == pytest.approx(TAU * math.log(50.0), abs=2 * H)
    # a failure before the segment starts, and one after it ends
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=1000) == pytest.approx(8.0, abs=2 * H)
    assert settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=10000) == pytest.approx(TAU * math.log(50.0), abs=2 * H)
    # leading axes: two lanes with their own i_fail equal the two 1-D calls
    both = settling_time(T, np.stack([z, z]), 0.0, 1.0, 2.0, 10.0, i_fail=np.array([6000, N]))
    assert both.shape == (2,)
    assert both[0] == settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=6000)
    assert both[1] == settling_time(T, z, 0.0, 1.0, 2.0, 10.0, i_fail=N)


def test_n2_overshoot_with_a_failure():
    # The underdamped up-step, whose peak is at 1 s. Before 0.5 s z is still below the new reference
    # (z(0.5) = 1 − e^(−0.5)/π = 0.807), so a run that failed there shows no overshoot.
    _, z = second_order(0.0, 1.0)
    assert z[500] == pytest.approx(1.0 - math.exp(-0.5) / math.pi, abs=1e-9)
    assert z[500] == pytest.approx(0.807, abs=5e-4) and z[:500].max() < 1.0
    assert step_overshoot(T, z, 0.0, 1.0, 0.0, T_H, i_fail=500) == 0.0
    assert step_overshoot(T, z, 0.0, 1.0, 0.0, T_H, i_fail=2000) == pytest.approx(100.0 * math.exp(-1.0), abs=1e-6)
    assert 100.0 * math.exp(-1.0) == pytest.approx(36.788, abs=5e-4)
    assert math.isnan(step_overshoot(T, z, 0.0, 1.0, 0.0, T_H, i_fail=0))  # no sample before the failure
    # leading axes: one i_fail per lane; samples from i_fail on are never read
    z_nan = z.copy()
    z_nan[2000:] = np.nan
    lanes = step_overshoot(T, np.stack([z, z_nan, z]), 0.0, 1.0, 0.0, T_H, i_fail=np.array([500, 2000, 0]))
    assert lanes.shape == (3,) and lanes[0] == 0.0 and math.isnan(lanes[2])
    assert lanes[1] == step_overshoot(T, z, 0.0, 1.0, 0.0, T_H, i_fail=2000)


def _drop_error():
    """|r − z| = 0.4·e^(−(t − 15)/0.5) m from 15 s on, 0 before: a decaying error after a drop at 15 s."""
    return np.where(T >= 15.0, 0.4 * np.exp(-(T - 15.0) / 0.5), 0.0)


def test_n3_peak_error_over_the_closed_window():
    r = np.zeros_like(T)
    err = _drop_error()
    assert T[15000] == 15.0 and T[20000] == 20.0
    err[14999] = 5.0  # one sample before the window
    err[20001] = 5.0  # one sample after it
    assert peak_error(T, r, -err, 15.0, 20.0) == pytest.approx(0.4, abs=1e-12)
    err[20000] = 0.7  # the window's last sample: [15 s, 20 s] is closed
    assert peak_error(T, r, -err, 15.0, 20.0) == pytest.approx(0.7, abs=1e-12)
    # censored like the ITAE: a failure inside the window counts as 10 m
    assert peak_error(T, r, -err, 15.0, 20.0, i_fail=18000) == 10.0


def test_n4_recovery_time_and_the_5_s_window():
    r = np.zeros_like(T)
    decay = _drop_error()
    expected = 0.5 * math.log(8.0)  # 0.4·e^(−s/0.5) = 0.05 at s = 0.5·ln 8
    assert expected == pytest.approx(1.0397, abs=5e-5)
    assert recovery_time(T, r, -decay, 15.0, T_H) == pytest.approx(expected, abs=2 * H)
    bump = decay.copy()
    bump[20500:20600] = 0.06  # 0.06 m on [20.5, 20.6) s, as a gust pulse would leave: the band reopens
    assert recovery_time(T, r, -bump, 15.0, T_H) == pytest.approx(5.6, abs=2 * H)
    assert recovery_time(T, r, r, 15.0, T_H) == 0.0  # z = r: never outside the band
    held = np.where(T >= 15.0, np.maximum(decay, 0.06), 0.0)  # never back inside 0.05 m
    assert recovery_time(T, r, -held, 15.0, T_H) == pytest.approx(9.0, abs=2 * H)  # the segment length
    # t_rec20's window: the same rule on [15, 20) s. The bump lies outside it.
    assert recovery_time(T, r, -bump, 15.0, 20.0) == pytest.approx(expected, abs=2 * H)
    assert recovery_time(T, r, -held, 15.0, 20.0) == pytest.approx(5.0, abs=2 * H)


def test_n5_rms_thrust_deviation():
    t_ref = 11.772
    t_c = t_ref + np.array([3.0, -4.0, 3.0, -4.0, 100.0, 100.0])
    assert rms_thrust_deviation(t_c, t_ref, 4) == pytest.approx(math.sqrt(12.5), rel=1e-9)
    assert math.sqrt(12.5) == pytest.approx(3.535534, abs=5e-7)
    assert rms_thrust_deviation(t_c, t_ref, 6) == pytest.approx(math.sqrt(20050.0 / 6.0), rel=1e-9)
    assert math.sqrt(20050.0 / 6.0) == pytest.approx(57.80715, abs=5e-6)
    assert math.isnan(rms_thrust_deviation(t_c, t_ref, 0))  # no command was simulated
    both = rms_thrust_deviation(np.stack([t_c, t_c]), t_ref, np.array([4, 6]))
    assert both.shape == (2,)
    assert both == pytest.approx([math.sqrt(12.5), math.sqrt(20050.0 / 6.0)], rel=1e-9)
    junk = t_c.copy()
    junk[4:] = np.nan  # steps from k_end on are never read
    assert rms_thrust_deviation(junk, t_ref, 4) == rms_thrust_deviation(t_c, t_ref, 4)


def test_n6_saturation_share():
    pre_sat = np.array([-1.0, 0.0, 10.0, 36.772, 36.8, 50.0, 20.0, 20.0])
    # outside [0, 36.772] N: −1, 36.8 and 50; the limits themselves are inside
    assert saturation_share(pre_sat, 0.0, 36.772, 8) == pytest.approx(37.5, abs=1e-12)
    assert saturation_share(pre_sat, 0.0, 36.772, 4) == pytest.approx(25.0, abs=1e-12)
    assert math.isnan(saturation_share(pre_sat, 0.0, 36.772, 0))
    both = saturation_share(np.stack([pre_sat, pre_sat]), 0.0, 36.772, np.array([8, 4]))
    assert both.tolist() == [37.5, 25.0]


def test_n7_occupancy_counts():
    e_n = np.array([-1.0, -0.95, 0.0, 0.05, 0.999, 1.0, 0.3])
    edot_n = np.array([1.0, 1.0, -0.05, 0.0, -1.0, -1.0, 0.3])
    counts = occupancy_counts(e_n, edot_n, 6)  # the seventh call is past k_end
    assert counts.shape == (20, 20) and counts.dtype == np.int64
    assert counts.sum() == 6
    # indexed [i_e, i_edot]; bin = min(floor((x + 1)·10), 19), so x = 1 belongs to the last bin
    assert (counts[0, 19], counts[10, 9], counts[10, 10], counts[19, 0]) == (2, 1, 1, 2)
    # leading axes are pooled, each with its own k_end
    pooled = occupancy_counts(np.stack([e_n, e_n]), np.stack([edot_n, edot_n]), np.array([6, 2]))
    assert pooled.sum() == 8 and pooled[0, 19] == 4
    outside = e_n.copy()
    outside[2] = 1.01
    with pytest.raises(ValueError):
        occupancy_counts(outside, edot_n, 6)
    assert occupancy_counts(outside, edot_n, 2).sum() == 2  # an uncounted step is never read
