"""Tune the three controllers on the tuning set: 5 restarts each, the same budget, cost and method for all.

Run from the repository root:  python -m scripts.tune --cores 8
Fifteen jobs (3 controllers x 5 restart seeds), one spawned process each, into outputs/runs/tuning/.
It then reads each controller's representative restart: the one with the lowest final best f. Nothing
is frozen here (scripts/freeze.py does that). A finished tuning is never run again; a cut-off one
resumes with the jobs that are missing. Expect several CPU hours in total.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402

from scripts.common import Run, fail  # noqa: E402

RUN_ID = "tuning"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cores", type=int, required=True, help="processes to run in parallel")
    args = parser.parse_args(argv)

    from src.scenarios.manifest import PATHS, TUNING_SET, load_listed_manifest
    from src.tuning.tuning import ARMS, load_inputs, read_restarts, run_jobs, selection

    inputs = load_inputs()
    spec = inputs.tuning
    run = Run(RUN_ID, exist_ok=True)
    if (run.dir / "summary.json").exists():
        return fail(run, f"{run.dir}/summary.json exists: this tuning is finished and is not run again")
    manifest = load_listed_manifest(TUNING_SET)
    config_sums = {**inputs.sums, PATHS[TUNING_SET]: manifest.file_sha256}
    jobs = [(arm, seed) for arm in ARMS for seed in spec.restart_seeds]
    records = run_jobs(jobs, n_evals=spec.N, cores=args.cores, run_dir=run.dir, config_sums=config_sums, log=run.log)
    restarts = read_restarts(run.dir, ARMS, spec.restart_seeds)
    sel = selection(restarts)
    reps = sel["representatives"]
    per_restart = {arm: {} for arm in ARMS}
    for (arm, seed), record in zip(jobs, records):
        per_restart[arm][seed] = {
            "f_best": record["f_best"], "J_best": record["J_best"], "penalty_best": record["penalty_best"],
            "n_fail_best": record["n_fail_best"], "pm_min_best": record["pm_min_best"], "i_best": record["i_best"],
            "theta_best": dict(zip(record["param_names"], record["theta_best"])),
            "x_best": dict(zip(record["param_names"], record["x_best"])), "cpu_s": record["cpu_s"]}
    cpu_s = sum(record["cpu_s"] for record in records)
    lines = [f"tuning: {len(jobs)} restarts of {spec.N} evaluations on the tuning set ({len(manifest.scenarios)} scenarios)"]
    for arm in ARMS:
        rep = per_restart[arm][reps[arm]]
        margin = "n/a" if rep["pm_min_best"] is None else f"{rep['pm_min_best']:.1f} deg"
        lines.append(f"{arm}: representative {reps[arm]}, f {rep['f_best']:.6f} (P {rep['penalty_best']:.4f}, "
                     f"{rep['n_fail_best']} failed, smallest phase margin {margin})")
        lines.append("  f per restart: " + ", ".join(f"{seed} {per_restart[arm][seed]['f_best']:.4f}" for seed in spec.restart_seeds))
    lines.append(f"CPU of the {len(jobs)} jobs: {cpu_s / 3600.0:.3f} h")
    return run.finish({"status": "done", "N": spec.N, "seeds": list(spec.restart_seeds), "representatives": reps,
                       "final_f": sel["final_f"], "restarts": per_restart, "jobs_cpu_s": cpu_s,
                       "manifest_sha256": manifest.file_sha256, "tuning_sha256": inputs.setup.sha256,
                       "fingerprint": records[0]["fingerprint"], "cma": records[0]["cma"]}, lines)


if __name__ == "__main__":
    raise SystemExit(main())
