"""Check the frozen parameter sets against the tuning code without re-running the tuning.

Run from the repository root:  python -m scripts.check_frozen
It scores every frozen set of configs/frozen/ on the tuning set with the tuning's own objective
(f = J + P + 100*n_fail) and compares f, J and n_fail with the values each file holds from its
tuning run. With --against <folder> it also compares the parameter values of a second frozen folder
(a re-run made with scripts/tune.py and scripts/freeze.py) bit for bit. One process, a minute or two.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402

from scripts.common import Run, stamp  # noqa: E402

FROZEN_DIR = "configs/frozen"
TOLERANCE = 1e-9  # on f and J; the count of bit-for-bit equal values is printed too


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frozen", default=FROZEN_DIR)
    parser.add_argument("--against", default=None, help="a second frozen folder to compare parameter values with")
    args = parser.parse_args(argv)

    from src.scenarios.manifest import TUNING_SET, load_listed_manifest
    from src.tuning.tuning import ARMS, all_sets, build_groups, groups_fingerprint, load_frozen_dir, load_inputs, score_theta

    inputs = load_inputs()
    manifest = load_listed_manifest(TUNING_SET)
    frozen = load_frozen_dir(args.frozen)
    thetas, seeds = all_sets(frozen, inputs)
    run = Run(f"check_frozen_{stamp()}")
    groups = build_groups(manifest, inputs.plant, inputs.loop_cfg)
    fingerprint = groups_fingerprint(groups)
    checked = exact = 0
    worst = 0.0
    bad = []
    for arm in ARMS:
        score = score_theta(inputs.arms[arm], thetas[arm], groups, inputs.plant, inputs.loop_cfg, inputs.cost,
                            inputs.setup.margin)
        for c, seed in enumerate(seeds[arm]):
            held = frozen["sets"][arm][seed]
            got = {"f": float(score["f"][c]), "J": float(score["J"][c]), "n_fail": int(score["n_fail"][c])}
            diff = max(abs(got["f"] - held.tuning["f"]), abs(got["J"] - held.tuning["J"]))
            worst = max(worst, diff)
            checked += 1
            exact += int(got["f"] == held.tuning["f"] and got["J"] == held.tuning["J"])
            same_arrays = held.provenance["exo_fingerprint"] == fingerprint
            if diff > TOLERANCE or got["n_fail"] != held.tuning["n_fail"] or not same_arrays:
                bad.append(f"{arm} {seed}")
    lines = [f"frozen sets scored on the tuning set: {checked}; f and J bit for bit equal to the files': {exact}; "
             f"largest difference {worst:.3g}",
             f"arrays: fingerprint {fingerprint}",
             "result: " + ("every set matches its file" if not bad else "MISMATCH in " + ", ".join(bad))]
    if args.against:
        other = load_frozen_dir(args.against)
        same = sum(other["sets"][arm].get(seed) is not None
                   and all(other["sets"][arm][seed].params[q].hex() == value.hex()
                           for q, value in frozen["sets"][arm][seed].params.items())
                   for arm in ARMS for seed in seeds[arm])
        lines.append(f"{args.against}: {same} of {checked} sets have bit for bit the same parameters; representatives "
                     + ("equal" if other["representatives"] == frozen["representatives"] else "DIFFER"))
    run.finish({"status": "pass" if not bad else "mismatch", "checked": checked, "exact": exact, "worst": worst,
                "mismatch": bad, "fingerprint": fingerprint, "frozen": args.frozen, "against": args.against}, lines)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
