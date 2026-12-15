"""Create an explicit Schema 5 coverage export and audit its native leaf inference.

The migrated model has identical weights but has NOT learned the new feature.
This is a coverage test, not a playing-strength comparison or model promotion.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

SKIP_UNTAP_FLAG = 16


def coverage_export(payload):
    """Set exactly one opt-in feature bit on a portable Schema 5 export."""
    if len(payload) < 16:
        raise ValueError("Truncated model header")
    magic, width, flags = struct.unpack_from("<8sII", payload)
    if not 1 <= width <= 1024 or flags & ~15 or flags & 8 and not flags & 1:
        raise ValueError("Expected a valid, unmodified legacy feature header")
    if magic != b"CARDPV07":
        if magic not in (b"CARDPV08", b"CARDPV09", b"CARDPV10") or len(payload) < 24:
            raise ValueError("Coverage export requires portable Schema 5")
        schema, pooling = struct.unpack_from("<II", payload, 16)
        if schema != 5 or pooling > 3 or magic == b"CARDPV08" and not pooling:
            raise ValueError("Coverage export requires valid Schema 5 pooling")
        if magic == b"CARDPV10":
            if len(payload) < 28 or pooling != 1 or struct.unpack_from("<I", payload, 24)[0] not in (1, 2):
                raise ValueError("Invalid contextual Schema 5 header")
    result = bytearray(payload)
    struct.pack_into("<I", result, 12, flags | SKIP_UNTAP_FLAG)
    return bytes(result)


def digest(payload):
    return sha256(payload).hexdigest()


def summarize(report):
    attempts = Counter(report["attempts"])
    total = sum(attempts.values())
    if not total or not attempts["ok"]:
        raise ValueError("Probe did not exercise successful neural inference")
    return dict(attempts=dict(attempts), total=total,
                failures=total - attempts["ok"], failure_fraction=1 - attempts["ok"] / total,
                skipped_untap=attempts["skipped_untap"],
                game_statuses=dict(Counter(str(row["status"]) for row in report["games"])),
                legacy_probe_parity=report["legacy_probe_parity"])


def prepare(args):
    original = args.model.read_bytes()
    modified = coverage_export(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(modified)
    print(f"Coverage-only export: {args.output}\nOriginal SHA256: {digest(original)}\nCoverage SHA256: {digest(modified)}")


def probe(args):
    original = args.model.read_bytes()
    modified = args.coverage_model.read_bytes()
    if coverage_export(original) != modified:
        raise ValueError("Expected the exact one-bit coverage export of --model")
    from benchmark_fitting import TOOLS, set_threads, write_report
    set_threads(os.environ, args.threads)
    sys.path.insert(0, str(TOOLS))
    import train_native as native
    from benchmark_leaf_distribution import leaf_sample
    width = struct.unpack_from("<I", original, 8)[0]
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, model in (("legacy", args.model), ("coverage", args.coverage_model)):
        print(f"Probe lane: {name}", flush=True)
        settings = SimpleNamespace(**vars(args))
        settings.model = model
        settings.check_legacy = True
        settings.leaves_per_stage = 64
        settings.min_branch_leaves = 4
        settings.sample_seed = 71
        try:
            _, report = leaf_sample(settings, native, {"open_lists": args.open_lists}, width, set())
        finally:
            if getattr(native, "_encoder", None):
                native._library.cards_pooled_model_destroy(native._encoder)
                native._encoder = None
        write_report(args.output / f"{name}.json", report)
        reports[name] = summarize(report)
    summary = dict(library_sha256=digest(args.library.read_bytes()),
                   model_sha256=digest(original), coverage_model_sha256=digest(modified),
                   seed=args.seed, iterations=args.iterations, worlds=args.worlds, depth=args.depth,
                   settlement=args.settlement, pairs_per_matchup=args.pairs_per_matchup,
                   open_lists=args.open_lists, lanes=reports,
                   identical_weights=True, trained_for_new_feature=False,
                   same_game_schedule_not_same_leaf_positions=True,
                   exercised_legacy_skipped_untap=reports["legacy"]["skipped_untap"] > 0)
    write_report(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if reports["coverage"]["skipped_untap"]:
        raise RuntimeError("Coverage lane still rejected a skipped-untap leaf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    check = commands.add_parser("probe")
    for command in (make, check):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for name in ("library", "coverage-model"):
        check.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 3486051400), ("threads", 1), ("worlds", 4), ("iterations", 128),
                          ("depth", 12), ("settlement", 8), ("turn-limit", 50),
                          ("decision-limit", 8000), ("pairs-per-matchup", 2)):
        check.add_argument(f"--{name}", type=int, default=default)
    check.add_argument("--open-lists", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        if not (1 <= args.worlds <= min(args.iterations, 64) and 1 <= args.iterations <= 1_000_000
                and 1 <= args.depth <= 128 and 0 <= args.settlement <= 128 and 1 <= args.threads <= 64
                and 0 <= args.seed < 2**32 - 100_000 and 1 <= args.pairs_per_matchup < 10_000
                and 1 <= args.turn_limit < 2**31 and 1 <= args.decision_limit < 2**31):
            parser.error("Invalid probe configuration")
        probe(args)


if __name__ == "__main__":
    main()
