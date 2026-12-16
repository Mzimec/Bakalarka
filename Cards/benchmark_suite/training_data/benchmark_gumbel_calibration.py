"""Fixed-position strict neural root calibration; no training or tournament promotion."""
import argparse
from collections import defaultdict
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, mean
import sys
import struct
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))


class Calibration(c.Structure):
    _fields_ = [("top_k", c.c_int32), ("world_aware", c.c_int32),
                ("q_scale", c.c_double), ("noise_scale", c.c_double), ("visit_offset", c.c_double)]


class RootRow(c.Structure):
    _fields_ = [("key", c.c_int32 * 8), ("policy_key", c.c_int32 * 8)] + [
        (name, c.c_int32) for name in ("visits", "selected", "decision_visits", "decision_worlds")
    ] + [(name, c.c_uint64) for name in ("plan_fingerprint", "world_fingerprint")] + [(name, c.c_double) for name in ("prior", "mean_value", "log_prior", "gumbel_noise",
                                         "decision_q", "decision_scale", "decision_score")]


# One-factor screens around baseline plus two combined variants; no Cartesian sweep.
# (top_k, world_aware, q_scale, noise_scale, visit_offset)
PRESETS = {
    "legacy": (16, 0, 2., 1., 0.),
    "q5": (16, 0, 5., 1., 0.),
    "q10": (16, 0, 10., 1., 0.),
    "q20": (16, 0, 20., 1., 0.),
    # Isolate visit scaling and noise; keep the candidate slate and world
    # schedule identical to q20. The budget preset is resolved per search.
    "q10-adaptive": (16, 0, 10., 1., 50.),
    "q20-adaptive": (16, 0, 20., 1., 50.),
    "q20-noise-zero": (16, 0, 20., 0., 0.),
    "q20-budget": (16, 0, 20., 1., 0.),
    "noise-half": (16, 0, 2., .5, 0.),
    "noise-zero": (16, 0, 2., 0., 0.),
    "k4": (4, 0, 2., 1., 0.),
    "k8": (8, 0, 2., 1., 0.),
    "worlds": (16, 1, 2., 1., 0.),
    "visit": (16, 0, 5., 1., 50.),
    "combined": (8, 1, 10., .5, 50.),
    "combined-zero": (8, 1, 10., 0., 50.),
}
DEFAULT_PRESETS = ("legacy", "q10", "noise-zero", "worlds", "visit", "combined", "combined-zero")
SLATES = {"ranked": (0, 5), "macro": (4, 6)}


def preset_for_budget(name, budget):
    """Resolve the actual native settings; only q20-budget varies with B."""
    if budget < 1:
        raise ValueError("Search budget must be positive")
    top_k, world_aware, q_scale, noise_scale, visit_offset = PRESETS[name]
    if name == "q20-budget":
        noise_scale *= min(1., (128. / budget) ** .5)
    return top_k, world_aware, q_scale, noise_scale, visit_offset


def row_dict(row):
    return {name: list(getattr(row, name)) if name.endswith("key") else getattr(row, name)
            for name, _ in RootRow._fields_}


def selected(rows):
    choices = [row for row in rows if row["selected"]]
    if len(choices) != 1 or choices[0]["visits"] < 1:
        raise ValueError("Missing or unvisited selected arm")
    return choices[0]


def reference_metrics(rows, reference, min_visits):
    """Reference Q is a proxy, not game-theoretic ground truth. Missing support stays null."""
    ref = {tuple(r["key"]): r for r in reference}
    if len(ref) != len(reference) or len({tuple(r["key"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate canonical arm keys")
    if set(ref) != {tuple(r["key"]) for r in rows}:
        raise ValueError("Root slate changed on the same position/seed")
    if any(r["policy_key"] != ref[tuple(r["key"])]["policy_key"] for r in rows):
        raise ValueError("Root policy grouping changed")
    if any(r["plan_fingerprint"] != ref[tuple(r["key"])]["plan_fingerprint"] for r in rows):
        raise ValueError("Compound plan changed for a canonical key")
    choice, target = selected(rows), selected(reference)
    observed = ref[tuple(choice["key"])]
    supported = [r["mean_value"] for r in reference if r["visits"] >= min_visits]
    q = observed["mean_value"] if observed["visits"] >= min_visits else None
    # Separate compound identity from policy identity, e.g. alternate mana payments.
    grouped = defaultdict(lambda: [0, 0.0])
    for r in reference:
        group = grouped[tuple(r["policy_key"])]
        group[0] += r["visits"]
        group[1] += r["mean_value"] * r["visits"]
    group_visits, group_total = grouped[tuple(choice["policy_key"])]
    group_q = group_total / group_visits if group_visits >= min_visits else None
    group_best = [total / visits for visits, total in grouped.values() if visits >= min_visits]
    return dict(raw_agreement=choice["key"] == target["key"],
                policy_agreement=choice["policy_key"] == target["policy_key"],
                reference_visits=observed["visits"], reference_q=q,
                reference_regret=max(supported) - q if q is not None and supported else None,
                reference_policy_visits=group_visits, reference_policy_q=group_q,
                reference_policy_regret=max(group_best) - group_q if group_q is not None and group_best else None)


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["slate"], record["budget"], record["preset"])].append(record)
    output = []
    for (slate, budget, preset), group in sorted(grouped.items()):
        def values(key):
            return [r[key] for r in group if r.get(key) is not None]
        # Repeated seeds on one position are not independent game samples.
        decisions = defaultdict(list)
        for r in group:
            decisions[r["position_id"]].append(r["selected_plan_fingerprint"])
        output.append(dict(slate=slate, budget=budget, preset=preset, searches=len(group), positions=len(decisions),
                           raw_agreement=mean(values("raw_agreement")), policy_agreement=mean(values("policy_agreement")),
                           supported_raw=len(values("reference_regret")), supported_policy=len(values("reference_policy_regret")),
                           mean_reference_regret=mean(values("reference_regret")) if values("reference_regret") else None,
                           mean_policy_regret=mean(values("reference_policy_regret")) if values("reference_policy_regret") else None,
                           median_ms=median(values("elapsed_ns")) / 1e6,
                           mean_coverage=mean(values("coverage")),
                           min_elimination_worlds=min(values("min_elimination_worlds")) if values("min_elimination_worlds") else None,
                           multi_seed_positions=sum(len(keys) > 1 for keys in decisions.values()),
                           unstable_positions=sum(len(set(keys)) > 1 for keys in decisions.values())))
    return output


def probe(dll, native, Result, failure_type, failure_details, position, config, options, mode, preset, scratch):
    plan, rows = scratch
    count, row_count = c.c_size_t(), c.c_size_t()
    result, failure = Result(), failure_type()
    settings = Calibration(*preset)
    before = dll.cards_priority_hash(position)
    start = perf_counter_ns()
    ok = dll.cards_priority_root_calibration(position, c.byref(config), c.byref(options), mode, c.byref(settings),
            c.byref(result), plan, len(plan), c.byref(count), rows, len(rows), c.byref(row_count), c.byref(failure))
    elapsed = perf_counter_ns() - start
    if not ok or failure.kind:
        raise RuntimeError(f"Strict root probe rejected mode={mode}: {failure_details(failure)}")
    if (before != dll.cards_priority_hash(position) or result.search.trajectories != config.iterations
            or result.heuristic_priors or result.heuristic_values or not count.value or not row_count.value):
        raise RuntimeError("Invalid fixed-position search result")
    arms = [row_dict(r) for r in rows[:row_count.value]]
    choice = selected(arms)
    fingerprints = {r["world_fingerprint"] for r in arms}
    if len(fingerprints) != 1:
        raise RuntimeError("Invalid world fingerprint diagnostic")
    eliminated = [r["decision_worlds"] for r in arms if r["visits"] and not r["selected"] and r["decision_worlds"] >= 0]
    return dict(elapsed_ns=elapsed, worlds=result.worlds, trajectories=result.search.trajectories,
                advances=result.search.advances, nodes=result.search.nodes, root_actions=len(arms),
                coverage=sum(r["visits"] > 0 for r in arms) / len(arms), selected_key=choice["key"],
                selected_policy_key=choice["policy_key"], selected_mean_value=choice["mean_value"],
                selected_plan_fingerprint=choice["plan_fingerprint"], world_fingerprint=choice["world_fingerprint"],
                min_elimination_worlds=min(eliminated) if eliminated else None,
                plan=[list(getattr(a, name) for name, _ in native._Action._fields_) for a in plan[:count.value]], arms=arms)


def bind(dll, native, Result, PositionImage, NativeNeuralFailure, Observer):
    ptr, integer, size = c.c_void_p, c.c_int, c.c_size_t
    image = c.POINTER(PositionImage)
    for name, restype, argtypes in (
        ("cards_start_game", ptr, (c.POINTER(native._GameConfig),)),
        ("cards_priority_destroy", None, (ptr,)),
        ("cards_priority_history_create", ptr, ()),
        ("cards_priority_history_destroy", None, (ptr,)),
        ("cards_priority_history_enable_features", None, (ptr,)),
        ("cards_priority_apply_with_history", integer, (ptr, native._Action, ptr, c.POINTER(native.Knowledge), image, image)),
        ("cards_priority_image", None, (ptr, image)),
        ("cards_priority_hash", c.c_uint64, (ptr,)),
        ("cards_priority_clear_undo", None, (ptr,)),
        ("cards_priority_actor", integer, (ptr,)),
        ("cards_priority_root_calibration", integer, (ptr, c.POINTER(native.Config), c.POINTER(native.CandidateSearchOptions),
            integer, c.POINTER(Calibration), c.POINTER(Result), c.POINTER(native._Action), size, c.POINTER(size),
            c.POINTER(RootRow), size, c.POINTER(size), c.POINTER(NativeNeuralFailure))),
        ("cards_play_neutral_candidate_match", integer, (c.POINTER(native._GameConfig), c.POINTER(native._Agent), integer,
            integer, c.POINTER(native._Report), Observer, ptr, c.POINTER(native.CandidateSearchOptions),
            c.POINTER(integer), c.POINTER(NativeNeuralFailure))),
    ):
        f = getattr(dll, name)
        f.restype, f.argtypes = restype, argtypes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--slates", nargs="+", choices=tuple(SLATES), default=list(SLATES))
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS), default=list(DEFAULT_PRESETS))
    parser.add_argument("--budgets", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--turns", nargs="+", type=int, default=[2, 5, 9, 13])
    parser.add_argument("--matchups", nargs="+", default=["white-blue", "black-red"])
    parser.add_argument("--seed-offsets", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--include-opening", action="store_true")
    parser.add_argument("--open-lists", action="store_true")
    for name, default in (("seed", 3486051400), ("worlds", 4), ("depth", 12), ("settlement", 8),
                          ("reference-budget", 512), ("reference-min-visits", 4), ("driver-budget", 32),
                          ("combat-width", 64), ("positions-per-turn", 1), ("turn-limit", 50),
                          ("decision-limit", 8000), ("threads", 1)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if (not 1 <= args.worlds <= min(64, args.driver_budget, *args.budgets)
            or args.reference_budget <= max(args.budgets) or args.reference_budget > 1_000_000
            or not 1 <= args.driver_budget <= 1_000_000 or not 1 <= args.turn_limit < 2**31
            or not 1 <= args.decision_limit < 2**31 or not 0 <= args.seed < 2**32
            or not 1 <= args.reference_min_visits <= args.reference_budget
            or not 1 <= args.depth <= 128 or not 0 <= args.settlement <= 64
            or not 2 <= args.combat_width <= 64 or not 1 <= args.positions_per_turn <= 20
            or not 1 <= args.threads <= 64 or any(t < 1 or t > args.turn_limit for t in args.turns)
            or any(len(set(xs)) != len(xs) for xs in (args.turns, args.budgets, args.slates, args.presets, args.seed_offsets, args.matchups))):
        parser.error("Invalid calibration configuration")
    payload = args.model.read_bytes()
    if len(payload) < 16 or payload[:8] not in (b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10") or struct.unpack_from("<I", payload, 12)[0] & 112 != 112:
        parser.error("Use a schema-5 model with compound and pregame coverage flags")
    from benchmark_fitting import set_threads
    set_threads(os.environ, args.threads)
    import train_native as native
    from strict_neural import NativeNeuralFailure, failure_details
    from game.simulation.native_match import _Observer
    from native.checks.differential import PositionImage
    from native.tools.compare.search_comparison import Result
    matchups = [tuple(x.split("-")) for x in args.matchups]
    if any(len(x) != 2 or x[0] == x[1] or not set(x) <= set(native.COLORS) for x in matchups):
        parser.error("Matchups must be color-color")
    driver_budget = (args.worlds, args.driver_budget, args.depth, args.settlement)
    native.initialize(args.library, args.model, driver_budget, True, schema=5)
    dll = native._library
    bind(dll, native, Result, PositionImage, NativeNeuralFailure, _Observer)
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    plan.update(library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                model_sha256=sha256(args.model.read_bytes()).hexdigest(), preset_settings={p: PRESETS[p] for p in args.presets},
                preset_settings_by_budget={str(b): {p: preset_for_budget(p, b) for p in args.presets}
                                           for b in args.budgets},
                completed_q=False, reference="same-slate high-budget strict PUCT; empirical Q proxy")
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    scratch = (native._Action * 4096)(), (RootRow * 65536)()
    options = {name: native.CandidateSearchOptions(0 if name == "ranked" else args.combat_width,
                                                    0 if name == "ranked" else args.combat_width, 1) for name in args.slates}
    base = native.CandidateSearchOptions(0, 0, 1)
    agents = (native._Agent * 2)(*[native._Agent(55, 3, *driver_budget, native._encoder) for _ in range(2)])
    records, missing = [], []
    position_count = 0
    try:
        with (args.output / "roots.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            for matchup_index, colors in enumerate(matchups):
                game_seed = (args.seed + matchup_index * 10000) & 0xffffffff
                game = native.create_game(colors, game_seed, matchup_index % 2, args.open_lists)
                game.menu_flags |= 1  # bounded match dispatch also enables ordinary mana offers
                position = dll.cards_start_game(c.byref(game))
                history = dll.cards_priority_history_create()
                if not position or not history:
                    if position: dll.cards_priority_destroy(position)
                    if history: dll.cards_priority_history_destroy(history)
                    raise RuntimeError("Failed to initialise replay")
                dll.cards_priority_history_enable_features(history)
                knowledge = native.Knowledge()
                before, after = PositionImage(), PositionImage()
                dll.cards_priority_image(position, c.byref(before))
                actor_seeds = [game_seed ^ 0x243f6a88, game_seed ^ 0x85a308d3]
                wanted = {t: args.positions_per_turn for t in args.turns}
                if args.include_opening:
                    wanted["opening"] = 1
                errors = []
                decision_id = 0
                report, failure = native._Report(), NativeNeuralFailure()
                @_Observer
                def observe(_, pointer):
                    nonlocal before, after, decision_id, position_count
                    try:
                        event = pointer.contents
                        if (before.turn != event.turn or before.phase != event.phase
                                or dll.cards_priority_actor(position) != event.actor):
                            raise RuntimeError("Replay diverged from committed driver event")
                        target = "opening" if event.phase == 16 else event.turn
                        if wanted.get(target, 0) and event.trajectories > 0:
                            position_id = f"{'-'.join(colors)}:{game_seed}:{decision_id}"
                            position_count += 1
                            for seed_offset in args.seed_offsets:
                                root_seed = (actor_seeds[event.actor] + seed_offset) & 0xffffffff
                                for slate in args.slates:
                                    control, gumbel = SLATES[slate]
                                    config = native.Config(root_seed, args.worlds, args.reference_budget, args.depth,
                                                knowledge, 3, args.settlement, native._encoder, history, 3)
                                    reference = probe(dll, native, Result, NativeNeuralFailure, failure_details,
                                                      position, config, options[slate], control, PRESETS["legacy"], scratch)
                                    common = dict(position_id=position_id, matchup=list(colors), turn=event.turn, phase=event.phase,
                                                  decision=event.decision, actor=event.actor, seed=root_seed, slate=slate)
                                    stream.write(json.dumps(dict(**common, budget=args.reference_budget, preset="reference", **reference), allow_nan=False) + "\n")
                                    for budget in args.budgets:
                                        config.iterations = budget
                                        for preset in ["puct", *args.presets]:
                                            result = probe(dll, native, Result, NativeNeuralFailure, failure_details, position, config,
                                                    options[slate], control if preset == "puct" else gumbel,
                                                    preset_for_budget("legacy" if preset == "puct" else preset, budget), scratch)
                                            if (result["worlds"] != reference["worlds"]
                                                    or result["world_fingerprint"] != reference["world_fingerprint"]):
                                                raise RuntimeError("Different admitted world pool on matched searches")
                                            metrics = reference_metrics(result["arms"], reference["arms"], args.reference_min_visits)
                                            row = dict(**common, budget=budget, preset=preset, **result, **metrics)
                                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                                            records.append({k: v for k, v in row.items() if k != "arms"})
                            wanted[target] -= 1
                            print(f"Compared {position_id}, turn={event.turn}, request={event.decision}", flush=True)
                        if event.trajectories:
                            actor_seeds[event.actor] = (actor_seeds[event.actor] + 1) & 0xffffffff
                        if not dll.cards_priority_apply_with_history(position, event.action, history, c.byref(knowledge),
                                                                     c.byref(before), c.byref(after)):
                            raise RuntimeError("Replay rejected driver action")
                        dll.cards_priority_clear_undo(position)
                        before, after = after, before
                        decision_id += 1
                        return int(any(wanted.values()))
                    except Exception as error:
                        errors.append(error)
                        return 0
                try:
                    ok = dll.cards_play_neutral_candidate_match(c.byref(game), agents, args.turn_limit, args.decision_limit,
                            c.byref(report), observe, None, (native.CandidateSearchOptions * 2)(base, base),
                            (c.c_int * 2)(0, 0), c.byref(failure))
                    if errors:
                        raise RuntimeError("Fixed-position driver failed") from errors[0]
                    if not ok or failure.kind or report.status not in (0, 1, 2, 3, 4) or (report.status == 4 and any(wanted.values())):
                        raise RuntimeError(f"Driver match rejected: {failure_details(failure)}")
                    missing.extend(dict(matchup=list(colors), target=key, missing=n) for key, n in wanted.items() if n)
                finally:
                    dll.cards_priority_history_destroy(history)
                    dll.cards_priority_destroy(position)
        if not records:
            raise RuntimeError("No eligible fixed positions collected")
        report = dict(positions=position_count, missing=missing, results=summarize(records))
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        dll.cards_pooled_model_destroy(native._encoder)
        native._encoder = None


if __name__ == "__main__":
    main()
