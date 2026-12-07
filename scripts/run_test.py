"""Run the 15 frozen parameter sets on the test set and write the run table.

Run from the repository root:  python -m scripts.run_test --out outputs/test_rerun
The test set has 300 scenarios (6 cells x 50 seeds), so this is 4,500 runs on one set of gust, noise
and reference arrays: the controllers compare run by run. It writes <out>/test_metrics.csv (one row
per controller, restart and scenario) and <out>/test_example.csv (one example run: the first
scenario of the cell F-D/R_E1, each controller's representative). With --compare it then says
whether each file is byte for byte the stored one under results/. No outcome is printed: the
statistics are scripts/stats.py's. One process, a few minutes.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

from scripts.common import Run, fail, stamp  # noqa: E402

ARMS = ("pid", "mamdani", "tsk")
FROZEN_DIR = "configs/frozen"
RESULTS_DIR = "results"
METRICS, EXAMPLE = "test_metrics.csv", "test_example.csv"
EXAMPLE_CELL = "F-D/R_E1"
EXAMPLE_COLUMNS = ("t", "r", "m", "z_pid", "z_mamdani", "z_tsk", "Tc_pid", "Tc_mamdani", "Tc_tsk")


def pick_example(scenarios, cell=EXAMPLE_CELL):
    """The example scenario: the first one of `cell` in manifest order; ValueError if the cell is empty."""
    in_cell = [sc for sc in scenarios if sc.cell == cell]
    if not in_cell:
        raise ValueError(f"example: no scenario in cell {cell}")
    return in_cell[0]


def example_csv(t, r, m, z, T_c) -> bytes:
    """The example table as CSV bytes: K rows at T_s, 7 significant digits, in `EXAMPLE_COLUMNS` order.

    t, r, m are length-K sequences; z and T_c are {arm: length-K sequence}. ValueError on a length
    that differs or a value that is not finite.
    """
    columns = [t, r, m, *(z[arm] for arm in ARMS), *(T_c[arm] for arm in ARMS)]
    K = len(t)
    if K == 0 or any(len(column) != K for column in columns):
        raise ValueError(f"example: columns of lengths {[len(column) for column in columns]}; expected {K} each")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(EXAMPLE_COLUMNS)
    for k in range(K):
        row = [float(column[k]) for column in columns]
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"example: a value that is not finite at row {k}")
        writer.writerow([f"{value:.7g}" for value in row])
    return out.getvalue().encode("utf-8")


def compare_files(new, stored) -> str:
    """One line: whether `new` is byte for byte `stored`, or how many lines differ."""
    a, b = Path(new).read_bytes(), Path(stored).read_bytes()
    if a == b:
        return f"{new}: identical to {stored} ({len(a)} bytes)"
    la, lb = a.splitlines(), b.splitlines()
    differ = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
    return f"{new}: DIFFERS from {stored} in {differ} of {max(len(la), len(lb))} lines"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="a folder for the two tables; an existing table is never overwritten")
    parser.add_argument("--frozen", default=FROZEN_DIR, help="the folder of frozen parameter sets")
    parser.add_argument("--compare", action="store_true", help="compare the tables with the stored ones under results/")
    args = parser.parse_args(argv)
    out = Path(args.out)
    for name in (METRICS, EXAMPLE):
        if (out / name).exists():
            return fail(None, f"{out / name} exists: a run table is never overwritten")

    import numpy as np

    from src.evaluation.test_runs import evaluate, load_feedforward, load_told, write_table
    from src.io.hashing import sha256_file
    from src.scenarios.manifest import TEST_SET, load_listed_manifest
    from src.tuning.tuning import all_sets, load_frozen_dir, load_inputs

    inputs = load_inputs()
    manifest = load_listed_manifest(TEST_SET)
    scenario = pick_example(manifest.scenarios)
    frozen = load_frozen_dir(args.frozen)  # every file against the folder's SHA256SUMS
    thetas, seeds = all_sets(frozen, inputs)
    reps = frozen["representatives"]
    n_sub = inputs.loop_cfg.n_sub
    example = {"z": {}, "T_c": {}}

    def keep(name, group, batch):
        if scenario.id not in group.ids:
            return
        c, s = list(seeds[name]).index(reps[name]), group.ids.index(scenario.id)
        example["z"][name] = np.array(batch.z[c, s, ::n_sub])  # (K,)
        example["T_c"][name] = np.array(batch.T_c[c, s])  # (K,)
        example["r"], example["m"], example["T_s"] = group.exo.r[s], group.exo.mass[s], group.exo.T_s

    run = Run(f"test_{stamp()}")
    result = evaluate(inputs.arms, thetas, seeds, reps, manifest, inputs.plant, inputs.loop_cfg, spec=load_feedforward(),
                      told=load_told(), fail_threshold=inputs.cost.error_threshold, on_batch=keep)
    expected = len(manifest.scenarios) * sum(len(v) for v in seeds.values())
    if result["lanes"] != expected:
        return fail(run, f"{result['lanes']} runs; expected {expected}")
    rows = write_table(result["rows"], out / METRICS)
    t = np.arange(len(example["r"])) * example["T_s"]
    with open(out / EXAMPLE, "xb") as fh:
        fh.write(example_csv(t, example["r"], example["m"], example["z"], example["T_c"]))
    lines = [f"test runs: {result['lanes']} done ({result['scenarios']} scenarios, {expected // result['scenarios']} "
             f"parameter sets), {result['batches']} batches; {rows} rows",
             f"arrays: fingerprint {result['fingerprint']}",
             f"frozen folder: {args.frozen}, SHA256SUMS {sha256_file(Path(args.frozen) / 'SHA256SUMS')}",
             f"{sha256_file(out / METRICS)}  {(out / METRICS).as_posix()}",
             f"{sha256_file(out / EXAMPLE)}  {(out / EXAMPLE).as_posix()}",
             f"example run {scenario.id} (seed {scenario.seed}); no outcome is printed"]
    if args.compare:
        lines += [compare_files(out / name, Path(RESULTS_DIR) / name) for name in (METRICS, EXAMPLE)]
    return run.finish({"status": "done", "frozen": args.frozen, "lanes": result["lanes"], "batches": result["batches"],
                       "scenarios": result["scenarios"], "fingerprint": result["fingerprint"],
                       "group_fingerprints": result["group_fingerprints"], "manifest_sha256": result["manifest_sha256"],
                       "representatives": reps, "example": scenario.id}, lines)


if __name__ == "__main__":
    raise SystemExit(main())
