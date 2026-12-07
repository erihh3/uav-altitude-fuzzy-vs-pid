"""The statistics script: a table with a known ratio, then the stored tables rebuilt and compared.

Run from the repository root. The last two tests run the bootstrap (B = 10,000) on the stored run
tables and compare every written table with the stored one, byte for byte.
"""

from __future__ import annotations

import pytest

from scripts import stats

RATIO = {"pid": 1.0, "mamdani": 0.9, "tsk": 0.99}  # each arm's ITAE as a multiple of the PID's, in every run


def _rows(cells=("a", "b"), per_cell=4, failed=()):
    """A run table as `read_table` gives it: 3 arms x 2 restarts x 8 scenarios, restart 2 representative."""
    rows = []
    for arm in stats.ARMS:
        for seed in (1, 2):
            for c, cell in enumerate(cells):
                for j in range(per_cell):
                    sid = f"{cell}-{j}"
                    base = 2.0 + 0.5 * j + c  # differs from run to run; the ratio between arms does not
                    fail = (arm, seed, sid) in failed
                    rows.append({"arm": arm, "seed": str(seed), "representative": str(int(seed == 2)), "id": sid,
                                 "cell": cell, "scenario_seed": str(100 + 10 * c + j), "failed": str(int(fail)),
                                 "t_fail": "3.5" if fail else "", "itae": repr(base * RATIO[arm]),
                                 "iae": repr(base * RATIO[arm] ** 0.5), "V": "10.0", "U_rms": "1.0", "sat_pct": "0.0",
                                 "Mp_1": "5.0", "Mp_2": "5.0", "ts_1": "1.0", "ts_2": "1.0", "e_drop": "", "t_rec": "",
                                 "t_rec20": ""})
    return rows


def _pooled(contrasts, name, metric="itae"):
    return next(row for row in contrasts if row["contrast"] == name and row["metric"] == metric and row["scope"] == "pooled")


def test_a_constant_ratio_is_recovered_with_a_zero_width_interval():
    contrasts = stats.ratios_only(_rows(), B=200)["contrasts"]
    assert len(contrasts) == 3 * 2 * 3  # contrasts x metrics x (pooled + two cells)
    for name, expected in (("mamdani_pid", 0.9), ("tsk_pid", 0.99), ("tsk_mamdani", 0.99 / 0.9)):
        row = _pooled(contrasts, name)
        assert row["rho"] == pytest.approx(expected, rel=1e-12)
        assert row["hi"] == pytest.approx(expected, rel=1e-9) and row["hi_alt"] == pytest.approx(expected, rel=1e-9)
        assert row["n"] == 8 and (row["n_fail_a"], row["n_fail_b"]) == (0, 0)
        assert row["win_rate"] == (100.0 if expected < 1.0 else 0.0)
    assert _pooled(contrasts, "mamdani_pid")["lo"] == pytest.approx(0.9, rel=1e-9)
    assert (_pooled(contrasts, "mamdani_pid")["level"], _pooled(contrasts, "mamdani_pid")["sides"]) == (0.975, "two")
    assert (_pooled(contrasts, "tsk_mamdani")["level"], _pooled(contrasts, "tsk_mamdani")["sides"]) == (0.95, "upper")
    assert _pooled(contrasts, "mamdani_pid", "iae")["rho"] == pytest.approx(0.9 ** 0.5, rel=1e-12)


def test_the_contrasts_use_the_representatives_and_count_their_failures():
    rows = _rows(failed={("mamdani", 2, "a-0"), ("pid", 1, "a-1")})  # the PID's failure is not its representative's
    row = _pooled(stats.ratios_only(rows, B=200)["contrasts"], "mamdani_pid")
    assert (row["n_fail_a"], row["n_fail_b"]) == (1, 0)


def test_a_table_with_a_missing_run_or_two_representatives_is_refused():
    rows = _rows()
    with pytest.raises(stats.TableError):
        stats.ratios_only(rows[:-1], B=200)
    for row in rows:
        if row["arm"] == "tsk":
            row["representative"] = "1"
    with pytest.raises(stats.TableError):
        stats.ratios_only(rows, B=200)


def test_the_stored_statistics_are_rebuilt_byte_for_byte(tmp_path, capsys):
    assert stats.main(["--out", str(tmp_path / "stats"), "--compare"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("identical to results/stats/") == 5 and "DIFFERS" not in printed
    assert (tmp_path / "stats" / "summary.json").is_file()


def test_the_first_tests_ratios_are_rebuilt_byte_for_byte(tmp_path, capsys):
    assert stats.main(["--ratios-only", "--table", "results/first_test_metrics.csv", "--out", str(tmp_path / "first"),
                       "--compare"]) == 0
    assert "identical to results/first_test_stats/contrasts.csv" in capsys.readouterr().out
