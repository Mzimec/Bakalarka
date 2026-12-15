"""P1.3b: isolate searched opening decisions with identical model weights.

The extra input columns have not been trained. This is a coverage and data
collection experiment, not a promotion gate.
"""
import argparse
from collections import Counter
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

from benchmark_compound_move_coverage import compound_export, COMPOUND_MOVE_FLAG
from benchmark_neutral_candidates import (
    MODES, audit_errors, game_score, play, schedule, summarize,
)
from strict_neural import NativeNeuralFailure

PREGAME_FLAG = 64


def pregame_export(payload):
    if len(payload) < 16:
        raise ValueError("Truncated model header")
    flags = struct.unpack_from("<I", payload, 12)[0]
    if flags & 48 != 48 or flags & ~63:
        raise ValueError("Expected the exact P1.2b compound coverage model")
    previous = bytearray(payload)
    struct.pack_into("<I", previous, 12, flags & ~COMPOUND_MOVE_FLAG)
    if compound_export(bytes(previous)) != payload:
        raise ValueError("Invalid compound model")
    struct.pack_into("<I", previous, 12, flags | PREGAME_FLAG)
    return bytes(previous)


def opening_errors(row, seats):
    errors = []
    for seat in range(2):
        work = row["opening"][seat]
        if seat in seats:
            if work.get("heuristic_priors", 0) or work.get("heuristic_values", 0):
                errors.append(f"opening_fallback_seat_{seat}")
            if not work.get("neural_priors", 0) or not work.get("neural_values", 0):
                errors.append(f"opening_not_exercised_seat_{seat}")
        elif work.get("neural_priors", 0) or work.get("neural_values", 0):
            errors.append(f"legacy_opening_changed_seat_{seat}")
    return errors


def prepare(args):
    source = args.model.read_bytes()
    result = pregame_export(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(result)
    print(f"Pregame-only export: {args.output}\nSource: {sha256(source).hexdigest()}\nExport: {sha256(result).hexdigest()}")


def probe(args):
    source, target = args.model.read_bytes(), args.pregame_model.read_bytes()
    if pregame_export(source) != target:
        raise ValueError("Expected identical weights and only the new feature flag")
    from benchmark_fitting import set_threads
    set_threads(os.environ, args.threads)
    import train_native as native
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE, _Observer
    args.output.mkdir(parents=True, exist_ok=False)
    budget = (args.worlds, args.iterations, args.depth, args.settlement)
    limits = (args.turn_limit, args.decision_limit)
    native.initialize(args.library, args.model, budget, True, schema=5)
    dll = native._library
    new = None
    try:
        new = native.load_model(dll, args.pregame_model, (5,))
        common = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                  c.POINTER(native._Report), _Observer, c.c_void_p, c.POINTER(native.CandidateSearchOptions))
        dll.cards_play_strict_neural_match.argtypes = (*common, c.POINTER(NativeNeuralFailure))
        dll.cards_play_strict_neural_match.restype = c.c_int
        dll.cards_play_neutral_candidate_match.argtypes = (*common, c.POINTER(c.c_int), c.POINTER(NativeNeuralFailure))
        dll.cards_play_neutral_candidate_match.restype = c.c_int
        modes = (MODES[args.mode],) * 2
        base = native.CandidateSearchOptions(0, 0, 1)
        opts = (native.CandidateSearchOptions * 2)(base, base)
        def agents(handles):
            return (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, h) for h in handles])
        rows, errors = [], Counter()
        totals = {"legacy": Counter(), "neural": Counter()}
        with (args.output / "games.jsonl").open("x", encoding="utf-8") as stream:
            for colors, seed, starter, seat in schedule(native.PAIRINGS, args.seed, args.pairs_per_matchup):
                handles = [native._encoder] * 2
                handles[seat] = new
                result = play(native, _Observer, agents(handles), opts,
                              native.create_game(colors, seed, starter, args.open_lists), modes, limits)
                row = dict(matchup="/".join(colors), seed=seed, starter=starter, neutral_seat=seat, **result)
                row["opening_errors"] = opening_errors(row, {seat})
                errors.update(row["opening_errors"])
                for name, ix in (("neural", seat), ("legacy", 1-seat)):
                    work = row["opening"][ix]
                    maximum = max(totals[name]["max_root_actions"], work.get("max_root_actions", 0))
                    totals[name].update(work)
                    totals[name]["max_root_actions"] = maximum
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
        # One additional full self-play game, without the legacy opening path.
        game = native.create_game(native.PAIRINGS[0], args.seed, 0, args.open_lists)
        control = play(native, _Observer, agents([new, new]), opts, game, modes, limits)
        control["neutral_seat"] = 0
        control["audit_errors"] = audit_errors(control) + opening_errors(control, {0, 1})
        result = summarize(rows)
        if errors:
            # Do not publish a strength estimate from games that violated opening isolation.
            result["neutral_score_on_complete_pairs"] = None
            result["neutral_score_bounds"] = None
        report = dict(base_model_sha256=sha256(source).hexdigest(), model_sha256=sha256(target).hexdigest(),
                      library_sha256=sha256(args.library.read_bytes()).hexdigest(), budget=budget, limits=limits,
                      seed=args.seed, mode=args.mode, open_lists=args.open_lists, identical_weights=True,
                      trained_for_pregame=False, results=result, opening_errors=dict(errors),
                      opening_work={k:dict(v) for k,v in totals.items()}, self_play_control=control)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        if args.require_clean and (errors or result["errors"] or result["terminal_games"] != len(rows)
                                   or control["audit_errors"] or game_score(control) is None):
            raise RuntimeError("Opening audit failed; inspect summary.json and games.jsonl")
    finally:
        if new:
            dll.cards_pooled_model_destroy(new)
        dll.cards_pooled_model_destroy(native._encoder)
        native._encoder = None


def audit_data(args):
    import numpy as np
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if not manifest.get("strict_neural") or not manifest.get("feature_flags", 0) & PREGAME_FLAG:
        raise ValueError("Not a strict pregame dataset")
    counts = Counter()
    for path in sorted(args.data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "phase" not in data.files:
                continue
            opening = data["phase"] == 16
            counts["positions"] += len(opening)
            counts["pregame"] += int(opening.sum())
            counts["dedicated_reservoir"] += int((opening & ((data["sample_buckets"] & 512) != 0)).sum())
            policy = opening & (data["policy_weight"] > 0) if "policy_weight" in data.files else opening
            counts["pregame_policy"] += int(policy.sum())
            for request, count in zip(*np.unique(data["decision"][opening], return_counts=True)):
                counts[f"decision_{int(request)}"] += int(count)
    report = dict(dataset=str(args.data), counts=dict(counts), feature_flags=manifest["feature_flags"],
                  candidate_mode=manifest.get("candidate_mode", "ranked"))
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if not counts["pregame_policy"] or not counts["dedicated_reservoir"]:
        raise RuntimeError("No retained pregame policy supervision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make, check, audit = (commands.add_parser(name) for name in ("prepare", "probe", "audit-data"))
    for command in (make, check):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for name in ("library", "pregame-model"):
        check.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed",3486051400),("worlds",4),("iterations",128),("depth",12),
                          ("settlement",8),("threads",1),("turn-limit",50),("decision-limit",8000),("pairs-per-matchup",1)):
        check.add_argument(f"--{name}", type=int, default=default)
    check.add_argument("--mode", choices=MODES, default="ranked")
    check.add_argument("--open-lists", action="store_true")
    check.add_argument("--require-clean", action="store_true")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "probe":
        if not (1 <= args.worlds <= min(args.iterations,64) and 1 <= args.iterations <= 1_000_000
                and 1 <= args.depth <= 128 and 0 <= args.settlement <= 64 and 1 <= args.threads <= 64
                and 1 <= args.pairs_per_matchup < 10_000 and 0 <= args.seed < 2**32-100_000
                and 1 <= args.turn_limit < 2**31 and 1 <= args.decision_limit < 2**31):
            parser.error("Invalid probe configuration")
        probe(args)
    elif args.command == "prepare":
        prepare(args)
    else:
        audit_data(args)


if __name__ == "__main__":
    main()
