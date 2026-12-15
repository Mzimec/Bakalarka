"""Strict candidate-slate and root-only Gumbel comparisons.

All seats share the exact same model. Gumbel lanes change only root selection.
Without flag 64, opening decisions are legacy; with it, both seats search the
opening using their respective candidate mode. This is a fixed-iteration
screen, not a promotion gate. Raw JSONL includes rejected/capped games.
"""
import argparse
from collections import Counter, defaultdict
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from strict_neural import NativeNeuralFailure, failure_details

MODES = {"ranked": 0, "atomic": 1, "sampled": 2, "neural": 3, "neural-macro": 4,
         "gumbel-ranked": 5, "gumbel-macro": 6,
         "q20-ranked": 7, "q20-macro": 8,
         "combined-zero-ranked": 9, "combined-zero-macro": 10}
GUMBEL_PRESETS = {
    "gumbel": dict(max_candidates=16, q_scale=2., noise_scale=1., visit_offset=0., world_aware=False),
    "q20": dict(max_candidates=16, q_scale=20., noise_scale=1., visit_offset=0., world_aware=False),
    "combined-zero": dict(max_candidates=8, q_scale=10., noise_scale=0., visit_offset=50., world_aware=True),
}
CONTROLS = {f"{preset}-{slate}": control for preset in GUMBEL_PRESETS
            for slate, control in (("ranked", "ranked"), ("macro", "neural-macro"))}


def gumbel_lane_settings(lane):
    preset = lane.rsplit("-", 1)[0]
    if lane not in CONTROLS:
        return None
    return dict(preset=preset, **GUMBEL_PRESETS[preset], world_schedule="per-arm cyclic", completed_q=False)


COUNTERS = ("neural_priors", "heuristic_priors", "neural_values", "heuristic_values")
WORK = ("trajectories", "advances", "nodes", "root_actions", "covered_actions", "elapsed_ns")
STATUS = {0: "win", 1: "draw", 2: "turn_limit", 3: "decision_limit", 4: "aborted", 5: "unsupported", 6: "error"}


def lane_configuration(lane, seat, combat_width):
    """Return mode IDs and symmetric slate widths for matched Gumbel controls."""
    control = CONTROLS.get(lane, "ranked")
    names = [control, control]
    names[seat] = lane
    wide = {"sampled", "neural", "neural-macro"} | {name for name, base in CONTROLS.items() if base == "neural-macro"}
    return [MODES[name] for name in names], [combat_width if name in wide else 0 for name in names]


def schedule(pairings, seed, pairs):
    """Same deck order, RNG seed and starter for the two opposing seat assignments."""
    for index, colors in enumerate(pairings):
        for repeat in range(pairs):
            for starter in (repeat % 2, 1 - repeat % 2):
                # Preserve P1.2's full opening schedule; two mirrored mode assignments
                # for each of its (deck, seed, starter) game configurations.
                for neutral_seat in (0, 1):
                    yield colors, seed + index * 10_000 + repeat, starter, neutral_seat


def report_dict(report):
    return dict(status=int(report.status), turn=int(report.turn), lost_players=int(report.lost_players),
                **{name: list(getattr(report, name)) for name in ("decisions", "searches", "trajectories", "advances")})


def game_score(row):
    """Never interpret an aborted/capped game or invalid ABI return as a draw."""
    if not row["ok"] or row["failure"] is not None or row.get("observer_error"):
        return None
    status = row["report"]["status"]
    lost = row["report"]["lost_players"]
    if status == 1 and lost == 3:
        return .5
    if status == 0 and lost in (1, 2):
        return float(not (lost & (1 << row["neutral_seat"])))
    return None


def audit_errors(row):
    errors = []
    report = row["report"]
    if not row["ok"]:
        errors.append("native_call_rejected")
    if row.get("observer_error"):
        errors.append("observer_error")
    if row["failure"] is not None:
        errors.append("strict_inference_rejected")
        if report["status"] != 4 or row["failure"]["root_id"] != row["committed_decisions"]:
            errors.append("invalid_rejection_boundary")
    elif report["status"] not in (0, 1, 2, 3):
        errors.append("native_match_failed_without_inference_diagnostic")
    if row["committed_decisions"] != sum(report["decisions"]):
        errors.append("decision_count_mismatch")
    if report["status"] in (0, 1) and game_score(row) is None and not errors:
        errors.append("invalid_terminal_report")
    for seat in row["postgame"]:
        if seat.get("heuristic_priors", 0) or seat.get("heuristic_values", 0):
            errors.append("heuristic_evaluation_committed")
            break
    return errors


def summarize(rows):
    pairs = defaultdict(dict)
    statuses, reasons, errors = Counter(), Counter(), Counter()
    work = {"ranked": Counter(), "neutral": Counter()}
    timings = {"ranked": [], "neutral": []}
    scores = []
    complete_pairs = []
    for row in rows:
        identity = (row["matchup"], row["seed"], row["starter"])
        seat = row["neutral_seat"]
        if seat not in (0, 1) or seat in pairs[identity]:
            raise ValueError(f"Invalid or duplicate mode assignment: {identity}/{seat}")
        score = game_score(row)
        row_errors = audit_errors(row)
        if row_errors:
            score = None
        pairs[identity][seat] = score
        statuses[STATUS.get(row["report"]["status"], "unknown")] += 1
        errors.update(row_errors)
        if row["failure"]:
            failure = row["failure"]
            reasons[f'{failure["kind_name"]}/{failure["status_name"]}'] += 1
        if score is not None:
            scores.append(score)
        # Work is reported for all committed roots, even in rejected/capped games.
        for role, index in (("neutral", seat), ("ranked", 1-seat)):
            values = row["postgame"][index]
            maximum = max(work[role]["max_root_actions"], values.get("max_root_actions", 0))
            work[role].update(values)
            work[role]["max_root_actions"] = maximum
            if values.get("searches", 0):
                timings[role].append(values["elapsed_ns"] / values["searches"] / 1e6)
    for identity, pair in pairs.items():
        if pair.keys() != {0, 1}:
            raise ValueError(f"Missing mirrored assignment: {identity}")
        if all(value is not None for value in pair.values()):
            complete_pairs.append((pair[0] + pair[1]) / 2)
    detail = {}
    for role, totals in work.items():
        searches = totals["searches"]
        detail[role] = dict(totals=dict(totals),
            mean_search_ms=totals["elapsed_ns"] / searches / 1e6 if searches else None,
            mean_root_actions=totals["root_actions"] / searches if searches else None,
            root_coverage=totals["covered_actions"] / totals["root_actions"] if totals["root_actions"] else None,
            median_game_mean_search_ms=median(timings[role]) if timings[role] else None)
    total = len(rows)
    return dict(games=total, statuses=dict(statuses), errors=dict(errors), failure_reasons=dict(reasons),
                terminal_games=len(scores), complete_mirrored_pairs=len(complete_pairs), scheduled_pairs=len(pairs),
                neutral_score_on_complete_pairs=sum(complete_pairs)/len(complete_pairs) if complete_pairs else None,
                # Worst/best assignment of every omitted game. No cutoff-as-draw imputation.
                neutral_score_bounds=[sum(scores)/total, (sum(scores)+total-len(scores))/total] if total else None,
                work=detail)


def play(native, observer_type, agents, options, game, modes, limits, legacy_abi=False):
    dll = native._library
    report = native._Report()
    failure = NativeNeuralFailure()
    trace = sha256()
    opening = [Counter(), Counter()]
    postgame = [Counter(), Counter()]
    errors = []
    decisions = 0

    @observer_type
    def observe(_, pointer):
        nonlocal decisions
        try:
            e = pointer.contents
            seat = int(e.actor)
            counters = (opening if e.phase == 16 else postgame)[seat]
            for key in COUNTERS:
                counters[key] += int(getattr(e, key))
            counters["decisions"] += 1
            if e.trajectories:
                counters["searches"] += 1
                for key in WORK:
                    counters[key] += int(getattr(e, key))
                counters["max_root_actions"] = max(counters["max_root_actions"], int(e.root_actions))
                if e.root_actions > e.trajectories:
                    counters["root_wider_than_budget"] += 1
            counters[f"action_{e.action.kind}"] += 1
            identity = (e.turn, e.phase, e.decision, seat, e.options,
                         tuple(getattr(e.action, name) for name, _ in native._Action._fields_),
                         e.trajectories, e.advances, e.nodes, e.root_actions, e.covered_actions,
                         *(getattr(e, key) for key in COUNTERS))
            trace.update((repr(identity) + "\n").encode("utf-8"))
            decisions += 1
            return 1
        except Exception as error:
            errors.append(repr(error))
            return 0

    start = perf_counter()
    common = (c.byref(game), agents, *limits, c.byref(report), observe, None, options)
    if legacy_abi:
        ok = dll.cards_play_strict_neural_match(*common, c.byref(failure))
    else:
        ok = dll.cards_play_neutral_candidate_match(*common, (c.c_int*2)(*modes), c.byref(failure))
    return dict(ok=bool(ok), report=report_dict(report), failure=failure_details(failure),
                opening=list(map(dict, opening)), postgame=list(map(dict, postgame)),
                observer_error="; ".join(errors), committed_decisions=decisions,
                trace_sha256=trace.hexdigest(), wall_seconds=perf_counter()-start)


def parity_signature(row):
    """Exclude timing, which is not expected to match across identical replays."""
    return {key: row[key] for key in ("ok", "report", "failure", "trace_sha256", "committed_decisions", "observer_error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 3486051400), ("threads", 1), ("worlds", 4), ("iterations", 128),
                          ("depth", 12), ("settlement", 8), ("turn-limit", 50),
                          ("decision-limit", 8000), ("pairs-per-matchup", 1), ("combat-width", 64)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lanes", choices=tuple(name for name in MODES if name != "ranked"),
                        nargs="+", default=["atomic", "sampled"])
    parser.add_argument("--open-lists", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()
    if (len(set(args.lanes)) != len(args.lanes) or not 1 <= args.worlds <= min(args.iterations,64)
            or not 1 <= args.iterations <= 1_000_000 or not 1 <= args.depth <= 128
            or not 0 <= args.settlement <= 64 or not 1 <= args.threads <= 64
            or not 0 <= args.seed < 2**32-100_000 or not 1 <= args.pairs_per_matchup < 10_000
            or not 2 <= args.combat_width <= 64 or not 1 <= args.turn_limit < 2**31
            or not 1 <= args.decision_limit < 2**31):
        parser.error("Invalid benchmark configuration")
    payload = args.model.read_bytes()
    if len(payload) < 16 or payload[:8] not in (b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10") or struct.unpack_from("<I",payload,12)[0] & 48 != 48:
        parser.error("Use the P1.2b compound coverage model with both coverage feature flags")
    neural_opening = bool(struct.unpack_from("<I", payload, 12)[0] & 64)
    from benchmark_fitting import set_threads
    set_threads(os.environ, args.threads)
    import train_native as native
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE, _Observer
    args.output.mkdir(parents=True, exist_ok=False)
    budget = (args.worlds,args.iterations,args.depth,args.settlement)
    limits = (args.turn_limit,args.decision_limit)
    native.initialize(args.library, args.model, budget, True, schema=5)
    dll = native._library
    common = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int,c.c_int,
              c.POINTER(native._Report),_Observer,c.c_void_p,c.POINTER(native.CandidateSearchOptions))
    dll.cards_play_strict_neural_match.argtypes = (*common,c.POINTER(NativeNeuralFailure))
    dll.cards_play_strict_neural_match.restype = c.c_int
    dll.cards_play_neutral_candidate_match.argtypes = (*common,c.POINTER(c.c_int),c.POINTER(NativeNeuralFailure))
    dll.cards_play_neutral_candidate_match.restype = c.c_int
    agents = (native._Agent*2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE,3,*budget,native._encoder) for _ in range(2)])
    cache = int(not args.no_cache)
    base = native.CandidateSearchOptions(0,0,cache)
    opts = (native.CandidateSearchOptions*2)(base,base)
    rows_by_lane = {}
    try:
        game = native.create_game(native.PAIRINGS[0],args.seed,0,args.open_lists)
        before = play(native,_Observer,agents,opts,game,(0,0),limits,legacy_abi=True)
        after = play(native,_Observer,agents,opts,game,(0,0),limits)
        parity = parity_signature(before)==parity_signature(after) and before["ok"] and before["failure"] is None and before["report"]["status"] in range(4) and not before["observer_error"]
        (args.output/"parity.json").write_text(json.dumps(dict(equal=parity,legacy=before,new=after),indent=2)+"\n",encoding="utf-8")
        if not parity:
            raise RuntimeError("Mode zero changed the legacy strict trace; inspect parity.json")
        plan = dict(library_sha256=sha256(args.library.read_bytes()).hexdigest(),model_sha256=sha256(payload).hexdigest(),budget=budget,
                    limits=limits,seed=args.seed,pairs_per_matchup=args.pairs_per_matchup,open_lists=args.open_lists,cache_menus=bool(cache),
                    combat_width=args.combat_width,lanes=args.lanes,neural_opening=neural_opening,
                    controls={lane: CONTROLS.get(lane, "ranked") for lane in args.lanes},
                    gumbel_by_lane={lane: gumbel_lane_settings(lane) for lane in args.lanes if lane in CONTROLS},
                    scope=("all searched phases" if neural_opening else "post-pregame") + ", identical neural weights, fixed iterations per search")
        (args.output/"plan.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8")
        for lane in args.lanes:
            rows = rows_by_lane[lane] = []
            with (args.output/f"{lane}.jsonl").open("x",encoding="utf-8") as stream:
                for colors,seed,starter,seat in schedule(native.PAIRINGS,args.seed,args.pairs_per_matchup):
                    modes, widths = lane_configuration(lane, seat, args.combat_width)
                    settings = [native.CandidateSearchOptions(width,width,cache) for width in widths]
                    game = native.create_game(colors,seed,starter,args.open_lists)
                    result = play(native,_Observer,agents,(native.CandidateSearchOptions*2)(*settings),game,modes,limits)
                    row = dict(matchup="/".join(colors),seed=seed,starter=starter,neutral_seat=seat,modes=modes,
                               control=CONTROLS.get(lane, "ranked"),widths=widths,**result)
                    row["audit_errors"] = audit_errors(row)
                    stream.write(json.dumps(row,allow_nan=False)+"\n"); stream.flush()
                    rows.append(row)
                    print(lane,row["matchup"],seed,starter,seat,STATUS.get(row["report"]["status"],"unknown"),
                          f'{row["wall_seconds"]:.2f}s',row["audit_errors"],flush=True)
            (args.output/f"{lane}-summary.json").write_text(json.dumps(summarize(rows),indent=2)+"\n",encoding="utf-8")
        opening_failures = Counter()
        if neural_opening:
            for rows in rows_by_lane.values():
                for row in rows:
                    for seat in row["opening"]:
                        if seat.get("heuristic_priors", 0) or seat.get("heuristic_values", 0):
                            opening_failures["opening_fallback"] += 1
                        if row["report"]["status"] in (0, 1) and not seat.get("neural_priors", 0):
                            opening_failures["missing_neural_opening"] += 1
        report = dict(**plan,legacy_mode_parity=parity,results={lane:summarize(rows) for lane,rows in rows_by_lane.items()},
                      trained_for_new_features=False,opening_policy_unchanged=not neural_opening,
                      opening_errors=dict(opening_failures))
        (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)
        if args.require_clean and (opening_failures or any(summary["errors"] for summary in report["results"].values())):
            raise RuntimeError("Neutral search failures detected; see summary and raw JSONL")
    finally:
        dll.cards_pooled_model_destroy(native._encoder)
        native._encoder = None


if __name__ == "__main__":
    main()
