"""Run the prespecified P0 arena matrix against one fixed G5 material baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
EVALUATOR = HERE.parents[1] / "tools" / "evaluate_native_prior.py"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_refit(directory, original_hash, initialization):
    report = json.loads((directory / "fit-summary.json").read_text(encoding="utf-8"))
    model = directory / "candidate.pv"
    if (report["original_model_sha256"] != original_hash or report["selected_model_sha256"] != digest(model)
            or report["head_initialization"] != initialization or not report["policy_logits_unchanged_python"]
            or not report["policy_logits_unchanged_native"]):
        raise ValueError(f"Refit provenance or policy parity failed: {directory}")
    return model


def build_lanes(original, existing, random):
    return [(f"alpha-{alpha}", original, alpha) for alpha in ("0", "0.25", "0.5", "0.75", "1")] + [
        ("arena-refit-existing", existing, "1"), ("arena-refit-random", random, "1")]


def run(args):
    original_hash = digest(args.model)
    existing = check_refit(args.refit_existing, original_hash, "existing")
    random = check_refit(args.refit_random, original_hash, "random")
    lanes = build_lanes(args.model, existing, random)
    args.output.mkdir(parents=True, exist_ok=False)
    common = [sys.executable, "-B", str(EVALUATOR), "--library", str(args.library), "--baseline-model", str(args.model),
              "--neural-value", "--final-neural-value", "--bounded-candidate", "--candidate-settings", "0", "0", "1",
              "--baseline-candidate-settings", "0", "0", "1", "--baseline-neural-leaf-weight", "0", "--worlds", "4",
              "--depth", "12", "--iterations", str(args.iterations), "--turn-limit", "50", "--decision-limit", "8000",
              "--jobs", str(args.jobs), "--pairs-per-matchup", str(args.pairs_per_matchup), "--seed", str(args.seed)]
    if args.open_lists:
        common.append("--open-lists")
    commands = {name: [*common, "--model", str(model), "--neural-leaf-weight", alpha, "--output", str(args.output / name)]
                for name, model, alpha in lanes}
    compare = [sys.executable, "-B", str(HERE / "compare_value_arenas.py"), "--reference", str(args.output / "alpha-1"),
               "--output", str(args.output / "comparison.json")]
    for name, _, _ in lanes:
        if name != "alpha-1":
            compare.extend(("--lane", str(args.output / name)))
    plan = dict(seed=args.seed, model_sha256=original_hash, library_sha256=digest(args.library),
                lane_hashes={name: digest(model) for name, model, _ in lanes}, commands=commands, comparison=compare)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    for name, command in commands.items():
        print(f"Running {name}", flush=True)
        with (args.output / f"{name}.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run(compare, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "refit-existing", "refit-random", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 3480021400), ("iterations", 128), ("jobs", 8), ("pairs-per-matchup", 10)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--open-lists", action="store_true")
    args = parser.parse_args()
    if not (4 <= args.iterations <= 1_000_000 and 1 <= args.jobs <= 61 and 1 <= args.pairs_per_matchup <= 10000
            and 0 <= args.seed <= 0xFFFFFFFF - 100_000):
        parser.error("Invalid search budget, worker count, pair count or seed")
    run(args)


if __name__ == "__main__":
    main()
