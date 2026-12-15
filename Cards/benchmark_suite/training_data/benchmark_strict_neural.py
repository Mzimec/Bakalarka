"""Matched permissive/strict inference experiment; no training or weight changes.

The strict path intentionally retains legacy opening decisions and ranked
candidate construction. It only eliminates post-pregame evaluation fallbacks.
"""
import argparse
from collections import Counter
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from strict_neural import NativeNeuralFailure, failure_details
from benchmark_encoder_coverage import coverage_export
from benchmark_compound_move_coverage import compound_export

COUNTERS = ("neural_priors", "heuristic_priors", "neural_values", "heuristic_values")


def compare_pair(permissive, strict):
    """Strict must reproduce successful prefixes, or stop before the first fallback."""
    failure = strict["failure"]
    first = permissive["first_fallback"]
    if any(strict["postgame"].get(k, 0) for k in ("heuristic_priors", "heuristic_values")):
        raise ValueError("Strict search committed a heuristic fallback")
    if permissive["report"]["status"] not in range(4):
        raise ValueError("Permissive match did not finish normally")
    if failure is None:
        if first is not None:
            raise ValueError("Strict match completed despite a permissive fallback")
        if strict["report"] != permissive["report"] or strict["trace_sha256"] != permissive["trace_sha256"]:
            raise ValueError("Strict mode changed a successful match")
        return "identical"
    if strict["report"]["status"] != 4:
        raise ValueError("Rejected inference must abort the match")
    if failure["root_id"] != strict["committed_decisions"]:
        raise ValueError("Rejected root was committed, or failure index is inconsistent")
    if first is None:
        # Stricter finite checks may detect something the legacy code accepted.
        raise ValueError(f"Strict rejection without recorded legacy fallback: {failure}")
    if failure["root_id"] != first["root_id"] or strict["trace_sha256"] != first["prefix_sha256"]:
        raise ValueError("Strict match diverged before the first permissive fallback")
    if failure["kind"] == 1 and not first["heuristic_priors"]:
        raise ValueError("Expected a policy fallback at rejected root")
    if failure["kind"] == 2 and not first["heuristic_values"]:
        raise ValueError("Expected a value fallback at rejected root")
    if failure["root_phase"] == 16:
        raise ValueError("Pregame should be outside the strict inference experiment")
    return "rejected_before_commit"


def report_dict(report):
    return dict(status=int(report.status), turn=int(report.turn), lost_players=int(report.lost_players),
                **{name: list(getattr(report, name)) for name in ("decisions", "searches", "trajectories", "advances")})


def play(native, observer_type, agents, options, game, strict, limits):
    function = native._library.cards_play_strict_neural_match if strict else native._library.cards_play_candidate_match
    report = native._Report()
    failure = NativeNeuralFailure()
    trace = sha256()
    opening, postgame = Counter(), Counter()
    errors = []
    first = None
    decisions = 0

    @observer_type
    def observe(_, pointer):
        nonlocal first, decisions
        try:
            e = pointer.contents
            counters = opening if e.phase == 16 else postgame
            for key in COUNTERS:
                counters[key] += int(getattr(e, key))
            if e.phase != 16 and first is None and (e.heuristic_priors or e.heuristic_values):
                first = dict(root_id=decisions, turn=int(e.turn), phase=int(e.phase), decision=int(e.decision),
                             actor=int(e.actor), prefix_sha256=trace.hexdigest(),
                             heuristic_priors=int(e.heuristic_priors), heuristic_values=int(e.heuristic_values))
            identity = (e.turn, e.phase, e.decision, e.actor,
                        tuple(getattr(e.action, name) for name, _ in native._Action._fields_),
                        e.trajectories, e.advances, e.nodes, *(getattr(e, key) for key in COUNTERS))
            trace.update((repr(identity) + "\n").encode("utf-8"))
            decisions += 1
            return 1
        except Exception as error:
            errors.append(error)
            return 0

    started = perf_counter()
    common = (c.byref(game), agents, *limits, c.byref(report), observe, None)
    ok = function(*common, options, c.byref(failure)) if strict else function(*common, 0, options)
    if errors:
        raise errors[0]
    details = failure_details(failure)
    if not ok or report.status not in (0, 1, 2, 3, 4):
        raise RuntimeError(f"Native match failed: return={ok}, report={report_dict(report)}, failure={details}")
    if decisions != sum(report.decisions):
        raise ValueError("Committed decision count differs from observer trace")
    if report.status == 4 and details is None:
        raise ValueError("Unexpected match abort without inference diagnostic")
    return dict(report=report_dict(report), failure=details, opening=dict(opening), postgame=dict(postgame),
                first_fallback=first, committed_decisions=decisions, trace_sha256=trace.hexdigest(),
                wall_seconds=perf_counter()-started)


def summarize(rows):
    counts = Counter(row["comparison"] for row in rows)
    reasons = Counter()
    failures = []
    permissive = Counter()
    strict = Counter()
    opening = Counter()
    for row in rows:
        permissive.update(row["permissive"]["postgame"])
        strict.update(row["strict"]["postgame"])
        opening.update(row["strict"]["opening"])
        if row["strict"]["failure"]:
            failure = row["strict"]["failure"]
            reasons[f'{failure["kind_name"]}/{failure["status_name"]}'] += 1
            failures.append({**{key: row[key] for key in ("matchup", "seed", "starter")}, **failure})
    return dict(games=len(rows), comparisons=dict(counts), first_failure_reasons=dict(reasons),
                permissive_postgame=dict(permissive), strict_committed_postgame=dict(strict),
                strict_opening=dict(opening), failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "coverage-model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 3486051400), ("threads", 1), ("worlds", 4), ("iterations", 128),
                          ("depth", 12), ("settlement", 8), ("turn-limit", 50),
                          ("decision-limit", 8000), ("pairs-per-matchup", 2)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--open-lists", action="store_true")
    parser.add_argument("--require-legacy-failure", action="store_true")
    parser.add_argument("--compound-model", type=Path, help="optional exact P1.2b export of the coverage model")
    parser.add_argument("--require-compound-clean", action="store_true", help="fail after reporting any rejection in the new lane")
    parser.add_argument("--compound-only", action="store_true", help="only rerun the new lane; old controls were measured in P1.2")
    args = parser.parse_args()
    if not (1 <= args.worlds <= min(args.iterations, 64) and 1 <= args.iterations <= 1_000_000
            and 1 <= args.depth <= 128 and 0 <= args.settlement <= 128 and 1 <= args.threads <= 64
            and 0 <= args.seed < 2**32 - 100_000 and 1 <= args.pairs_per_matchup < 10_000
            and 1 <= args.turn_limit < 2**31 and 1 <= args.decision_limit < 2**31):
        parser.error("Invalid benchmark configuration")
    original, coverage = args.model.read_bytes(), args.coverage_model.read_bytes()
    if coverage_export(original) != coverage:
        parser.error("Use the exact P1.1 one-bit coverage export of the original model")
    compound = args.compound_model.read_bytes() if args.compound_model else None
    if compound is not None and compound_export(coverage) != compound:
        parser.error("Use the exact P1.2b one-bit export of the coverage model")
    if (args.require_compound_clean or args.compound_only) and compound is None:
        parser.error("Compound experiment options require --compound-model")
    if args.compound_only and args.require_legacy_failure:
        parser.error("--compound-only cannot require a legacy rejection")
    import os
    from benchmark_fitting import set_threads
    set_threads(os.environ, args.threads)
    import train_native as native
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE, _Observer
    args.output.mkdir(parents=True, exist_ok=False)
    budget = (args.worlds, args.iterations, args.depth, args.settlement)
    summary = {}
    lanes = [("legacy", args.model), ("coverage", args.coverage_model)]
    if args.compound_model:
        lanes.append(("compound", args.compound_model))
    if args.compound_only:
        lanes = lanes[-1:]
    for lane, path in lanes:
        native.initialize(args.library, path, budget, True, schema=5)
        try:
            dll = native._library
            common = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                      c.POINTER(native._Report), _Observer, c.c_void_p)
            dll.cards_play_candidate_match.argtypes = (*common, c.c_int64, c.POINTER(native.CandidateSearchOptions))
            dll.cards_play_candidate_match.restype = c.c_int
            dll.cards_play_strict_neural_match.argtypes = (*common, c.POINTER(native.CandidateSearchOptions),
                                                          c.POINTER(NativeNeuralFailure))
            dll.cards_play_strict_neural_match.restype = c.c_int
            agents = (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, native._encoder)
                                            for _ in range(2)])
            options = (native.CandidateSearchOptions * 2)(*[native.CandidateSearchOptions(0, 0, 1) for _ in range(2)])
            rows = []
            with (args.output / f"{lane}.jsonl").open("x", encoding="utf-8") as stream:
                for i, colors in enumerate(native.PAIRINGS):
                    for repeat in range(args.pairs_per_matchup):
                        seed = args.seed + i * 10_000 + repeat
                        for starter in (0, 1):
                            results = []
                            for strict in (False, True):
                                game = native.create_game(colors, seed, starter, args.open_lists)
                                results.append(play(native, _Observer, agents, options, game, strict,
                                                    (args.turn_limit, args.decision_limit)))
                            row = dict(matchup="/".join(colors), seed=seed, starter=starter,
                                       permissive=results[0], strict=results[1])
                            # Persist raw results before asserting parity, including a failed comparison.
                            try:
                                row["comparison"] = compare_pair(*results)
                            except ValueError as error:
                                row["comparison"] = "mismatch"
                                row["error"] = str(error)
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                            stream.flush()
                            rows.append(row)
                            print(lane, row["matchup"], seed, starter, row["comparison"], flush=True)
            summary[lane] = summarize(rows)
        finally:
            native._library.cards_pooled_model_destroy(native._encoder)
            native._encoder = None
    report = dict(library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                  model_sha256=sha256(original).hexdigest(), coverage_model_sha256=sha256(coverage).hexdigest(),
                  budget=budget, seed=args.seed, pairs_per_matchup=args.pairs_per_matchup,
                  open_lists=args.open_lists, limits=[args.turn_limit, args.decision_limit], lanes=summary,
                  scope="post-pregame bounded neural evaluations; legacy candidate generation remains",
                  coverage_has_rejection=(bool(summary["coverage"]["failures"]) if "coverage" in summary else None))
    if compound is not None:
        report.update(compound_model_sha256=sha256(compound).hexdigest(),
                      compound_has_rejection=bool(summary["compound"]["failures"]),
                      identical_weights=True, trained_for_compound_features=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if any(lane["comparisons"].get("mismatch", 0) for lane in summary.values()):
        raise RuntimeError("Strict parity mismatch; see JSONL records")
    if args.require_legacy_failure and not summary["legacy"]["failures"]:
        raise RuntimeError("No legacy rejection exercised; choose more seeds")
    if args.require_compound_clean and summary["compound"]["failures"]:
        raise RuntimeError("Compound coverage still has rejected inference; inspect summary.json")


if __name__ == "__main__":
    main()
