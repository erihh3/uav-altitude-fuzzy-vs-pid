"""Freeze the 15 parameter sets of a finished tuning (scripts/tune.py) into a folder.

Run from the repository root:  python -m scripts.freeze --out outputs/frozen_rerun
One <arm>_<seed>.yaml per restart (the restart's best counted candidate), representatives.yaml and
the folder's SHA256SUMS. A folder that holds anything is never written into, so the sets shipped in
configs/frozen/ stay as they are: a re-run goes to another folder and is compared with them by
scripts/check_frozen.py (--against). Nothing is simulated here.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from scripts.common import Run, fail, stamp  # noqa: E402
from scripts.tune import RUN_ID as TUNING_RUN  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="an empty or new folder for the frozen sets")
    args = parser.parse_args(argv)
    out = Path(args.out).as_posix().rstrip("/")

    from src.io.hashing import sha256_file
    from src.scenarios.manifest import TUNING_SET, load_listed_manifest
    from src.tuning.tuning import ARMS, freeze, load_frozen_dir, load_inputs, read_restarts, selection

    inputs = load_inputs()
    tune_dir = Path("outputs/runs") / TUNING_RUN
    if not (tune_dir / "summary.json").is_file():
        return fail(None, f"{tune_dir}/summary.json is missing: the tuning is not finished")
    done = json.loads((tune_dir / "summary.json").read_text(encoding="utf-8"))
    if done["tuning_sha256"] != inputs.setup.sha256:
        return fail(None, f"{tune_dir}: tuned with other settings than configs/tuning.yaml holds now")
    run = Run(f"freeze_{stamp()}")
    manifest = load_listed_manifest(TUNING_SET)
    restarts = read_restarts(tune_dir, ARMS, inputs.tuning.restart_seeds)
    sel = selection(restarts)
    if sel["representatives"] != {arm: int(seed) for arm, seed in done["representatives"].items()}:
        return fail(run, "the representatives read now differ from the tuning summary's")
    written = freeze(restarts, sel, inputs, frozen_dir=out, manifest_sha256=manifest.file_sha256)
    back = load_frozen_dir(out)
    n_sets = len(ARMS) * len(inputs.tuning.restart_seeds)
    if back["representatives"] != sel["representatives"] or sum(len(v) for v in back["sets"].values()) != n_sets:
        return fail(run, f"{out} does not read back as {n_sets} sets with the same representatives")
    sums = written["sums"]
    lines = [f"frozen: {n_sets} sets from {tune_dir.as_posix()}, in {out}",
             "representatives: " + ", ".join(f"{arm} {seed}" for arm, seed in sel["representatives"].items()),
             f"sha256 of {sums}: {sha256_file(sums)}"]
    return run.finish({"status": "frozen", "folder": out, "files": written["files"], "sums_sha256": sha256_file(sums),
                       "representatives": sel["representatives"], "final_f": sel["final_f"]}, lines)


if __name__ == "__main__":
    raise SystemExit(main())
