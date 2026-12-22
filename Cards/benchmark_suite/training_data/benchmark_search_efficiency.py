"""P45: cache + policy scope + joint expansion leaf, with fixed-budget paired arenas.

All profiles are opt-in. Screen and arena are independent, with disjoint seeds.
Timing ratios are measured, not claimed as hard equal-clock budgets.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import traceback
from copy import copy
from time import perf_counter

import benchmark_policy_scope as p44

p37, arena, reuse = p44.p37, p44.arena, p44.reuse
I, P = p44.I, p44.P
EXP_NAMES = ("trajectories", "stops", "joint", "opponent_joint",
             "opponent_separate", "cutoff_values", "terminal")
INFO_NAMES = ("searches", "tree_nodes", "new_nodes", "new_nodes_with_policy",
              "same_actor_separate", "policy_on_known_nodes", "policy_on_forced_menus", "root_policy_calls")
CACHE_NAMES = ("requests", "hits", "input_mismatches", "stores", "capacity_bypasses",
               "verified", "failures", "stored_bytes")
CACHE_MISMATCH_NAMES = tuple("mismatch_"+name for name in
    ("canonical_actions", "state", "entities", "relations", "decks", "requirements", "action_features", "layout"))
SEARCH_NAMES = ("searches", "trajectories", "neural_priors", "neural_values",
                "heuristic_priors", "heuristic_values")
FRONTIER_NAMES = ("searches", "trajectories", "expansions", "terminals", "emergency_cutoffs",
                  "deadline_cutoffs", "other_cutoffs", "macro_steps", "node_visits", "max_steps")
FRONTIER_PROFILES = {name:256 for name in ("infoset-frontier", "infoset-cache-frontier",
                                         "infoset-frontier-root-view", "infoset-cache-frontier-root-view")}
# (policy transition depth, internal atomic cap, memo, expansion mode)
PROFILES = {
    "full": (-1, 0, 0, 0),
    "full-memo": (-1, 0, 1, 0),
    "root-full": (0, 0, 0, 0),
    "root-memo": (0, 0, 1, 0),
    "depth2-memo": (2, 8, 1, 0),
    "expansion": (-1, 0, 1, 1),
    "expansion-root-view": (-1, 0, 1, 2),
    "expansion-no-memo": (-1, 0, 0, 1),
    "infoset-expansion": (-1, 0, 1, 3),
    "infoset-expansion-root-view": (-1, 0, 1, 4),
    "infoset-expansion-no-memo": (-1, 0, 0, 3),
    "infoset-cache": (-1, 0, 1, 3),
    "infoset-cache-root-view": (-1, 0, 1, 4),
    "infoset-frontier": (-1, 0, 1, 3),
    "infoset-cache-frontier": (-1, 0, 1, 3),
    "infoset-frontier-root-view": (-1, 0, 1, 4),
    "infoset-cache-frontier-root-view": (-1, 0, 1, 4),
}
# Each label identifies a profile and optional absolute or multiplied budget.
DEFAULT_LANES = ("full", "full-memo", "root-full", "root-memo",
                 "root-memo@2x", "root-memo@3x", "depth2-memo",
                 "expansion-no-memo", "expansion", "expansion-root-view")
DEFAULT_ARENA = ("root-memo", "root-memo@2x", "root-memo@3x",
                 "depth2-memo", "expansion", "expansion-root-view")


def parse_lane(label, iterations):
    name, sep, budget = label.partition("@")
    if name not in PROFILES:
        raise ValueError(f"Unknown profile: {name}")
    if not sep:
        amount = iterations
    elif budget in ("2x", "3x"):
        amount = iterations * int(budget[0])
    elif budget.isascii() and budget.isdecimal():
        amount = int(budget)
    else:
        raise ValueError(f"Invalid trajectory suffix: {label}")
    if not 1 <= amount <= 4096:
        raise ValueError(f"Invalid trajectory budget: {label}")
    return name, amount


def bind(path):
    dll = p44.bind(path)
    frontier = getattr(dll, "cards_native_model_set_information_frontier", None)
    if frontier is not None:
        frontier.argtypes = (P,I)
        frontier.restype = I
        dll.cards_native_model_information_frontier_limit.argtypes = (P,)
        dll.cards_native_model_information_frontier_limit.restype = I
        dll.cards_native_model_information_frontier_stats.argtypes = (P,c.POINTER(c.c_uint64),c.c_size_t)
        dll.cards_native_model_information_frontier_stats.restype = I
    dll.cards_native_model_set_expansion_leaf.argtypes = (P, I)
    dll.cards_native_model_set_expansion_leaf.restype = I
    dll.cards_native_model_expansion_leaf_stats.argtypes = (P, c.POINTER(c.c_uint64), c.c_size_t)
    dll.cards_native_model_expansion_leaf_stats.restype = I
    info = getattr(dll, "cards_native_model_information_expansion_stats", None)
    if info is not None:
        info.argtypes = (P, c.POINTER(c.c_uint64), c.c_size_t)
        info.restype = I
    cache = getattr(dll, "cards_native_model_set_information_cache", None)
    if cache is not None:
        cache.argtypes = (P,I,I)
        cache.restype = I
        getter = dll.cards_native_model_information_cache_stats
        getter.argtypes = (P,c.POINTER(c.c_uint64),c.c_size_t)
        getter.restype = I
        mismatches = getattr(dll, "cards_native_model_information_cache_mismatches", None)
        if mismatches is not None:
            mismatches.argtypes = (P,c.POINTER(c.c_uint64),c.c_size_t)
            mismatches.restype = I
    dll.cards_native_model_set_search_accounting.argtypes = (P,I)
    dll.cards_native_model_set_search_accounting.restype = I
    dll.cards_native_model_search_work_totals.argtypes = (P,c.POINTER(c.c_uint64),c.c_size_t)
    dll.cards_native_model_search_work_totals.restype = I
    return dll


def configure(dll, model, name, verify=False):
    depth, width, memo, expansion = PROFILES[name]
    frontier = getattr(dll, "cards_native_model_set_information_frontier", None)
    if frontier is not None and not frontier(model,0):
        raise RuntimeError("Cannot reset information frontier")
    cache = getattr(dll, "cards_native_model_set_information_cache", None)
    if cache is not None and not cache(model,0,0):
        raise RuntimeError("Cannot reset information cache")
    if not dll.cards_native_model_set_expansion_leaf(model, 0):
        raise RuntimeError("Cannot reset expansion mode")
    if not dll.cards_native_model_set_search_scope(model, depth, width, memo, int(verify)):
        raise RuntimeError(f"Scope rejected: {name}")
    if not dll.cards_native_model_set_expansion_leaf(model, expansion):
        raise RuntimeError(f"Expansion mode rejected: {name}")
    if name.startswith("infoset-cache") and (cache is None or not cache(model,1,int(verify))):
        raise RuntimeError("Information cache requires P49 and information expansion")
    if name in FRONTIER_PROFILES and (frontier is None or not frontier(model,FRONTIER_PROFILES[name])):
        raise RuntimeError("Information frontier requires P50")
    if not dll.cards_native_model_set_search_accounting(model,1):
        raise RuntimeError("Search accounting rejected")


def expansion_stats(dll, model):
    counts = (c.c_uint64 * len(EXP_NAMES))()
    if not dll.cards_native_model_expansion_leaf_stats(model, counts, len(counts)):
        raise RuntimeError("Expansion ABI mismatch")
    return dict(zip(EXP_NAMES, counts))


def information_stats(dll, model):
    getter = getattr(dll, "cards_native_model_information_expansion_stats", None)
    if getter is None:
        return None  # P45/P46 binaries remain usable for legacy profiles.
    counts = (c.c_uint64 * len(INFO_NAMES))()
    if not getter(model, counts, len(counts)):
        raise RuntimeError("Information expansion ABI mismatch")
    return dict(zip(INFO_NAMES, counts))


def information_cache_stats(dll, model):
    getter = getattr(dll, "cards_native_model_information_cache_stats", None)
    if getter is None:
        return None
    counts = (c.c_uint64 * len(CACHE_NAMES))()
    if not getter(model, counts, len(counts)):
        raise RuntimeError("Information cache ABI mismatch")
    result = dict(zip(CACHE_NAMES, counts))
    diagnostics = getattr(dll, "cards_native_model_information_cache_mismatches", None)
    if diagnostics is not None:
        counts = (c.c_uint64 * len(CACHE_MISMATCH_NAMES))()
        if not diagnostics(model,counts,len(counts)):
            raise RuntimeError("Information cache mismatch ABI mismatch")
        result.update(zip(CACHE_MISMATCH_NAMES,counts))
    return result


def information_frontier_stats(dll, model):
    getter = getattr(dll, "cards_native_model_information_frontier_stats", None)
    if getter is None:
        return None
    counts = (c.c_uint64 * len(FRONTIER_NAMES))()
    if not getter(model,counts,len(counts)):
        raise RuntimeError("Information frontier ABI mismatch")
    return dict(zip(FRONTIER_NAMES,counts))


def search_totals(dll, model):
    counts = (c.c_uint64 * len(SEARCH_NAMES))()
    if not dll.cards_native_model_search_work_totals(model, counts, len(counts)):
        raise RuntimeError("Search work ABI mismatch")
    return dict(zip(SEARCH_NAMES, counts))


def validate_totals(native, searches, trajectories):
    if (native["searches"],native["trajectories"]) != (searches,trajectories):
        raise RuntimeError(f"Native search work differs from match report: "
                           f"{native=}, report {searches=}, {trajectories=}")
    if native["heuristic_priors"] or native["heuristic_values"]:
        raise RuntimeError(f"Strict search used heuristic fallback: {native}")


def collection_accounting(result, native):
    # Training history callback deliberately excludes singleton canonical menus;
    # all native successful searches (including those roots) count in memo stats.
    searches=sum(sum(r["report"]["searches"]) for r in result["results"])
    trajectories=sum(sum(r["report"]["trajectories"]) for r in result["results"])
    validate_totals(native,searches,trajectories)
    observed=result["work"]
    if any(r["work"]["observed_roots"]>sum(r["report"]["searches"]) for r in result["results"]):
        raise RuntimeError("Training observer counted more roots than match")
    omitted=searches-observed["observed_roots"]
    if omitted < 0:
        raise RuntimeError("Training root count exceeds native searches")
    missing={k:native[k]-observed[k] for k in ("neural_priors","neural_values")}
    if any(v<0 for v in missing.values()) or (not omitted and any(missing.values())):
        raise RuntimeError(f"Training observer disagrees with native search work: {native=}, {observed=}")
    return dict(native_search_work=native,observed_training_roots=observed["observed_roots"],
                unobserved_searches=omitted,unobserved_neural_work=missing)


def summarize_work(work, roots, trajectories, memo, expansion, profile, information=None, information_cache=None):
    """Logical value counts include joint backups and (in collection) root values.

    A cached value is not a physical forward. A joint backup already belongs
    to a counted policy forward; subtract it exactly once.
    """
    if not roots:
        raise RuntimeError("No search roots")
    depth, width, memo_mode, expansion_mode = PROFILES[profile]
    priors, values = work["neural_priors"], work["neural_values"]
    if depth == 0 and priors > roots:
        raise RuntimeError("Unexpected internal neural policy")
    if memo["failures"] or memo["hits"] > memo["requests"]:
        raise RuntimeError("Invalid memo accounting")
    joint = expansion["joint"]
    if expansion_mode:
        if expansion["trajectories"] != trajectories:
            raise RuntimeError("Expansion trajectory accounting mismatch")
        separate_same = information["same_actor_separate"] if expansion_mode >= 3 and information else 0
        if expansion["stops"] != joint + expansion["opponent_separate"] + separate_same:
            raise RuntimeError("Expansion stop accounting mismatch")
        if trajectories != expansion["stops"] + expansion["cutoff_values"] + expansion["terminal"]:
            raise RuntimeError("Expansion leaf accounting mismatch")
        if expansion["opponent_joint"] > joint or (expansion_mode < 3 and not expansion["stops"]):
            raise RuntimeError("Invalid or unexercised physical expansion")
        if expansion_mode >= 3:
            if information is None:
                raise RuntimeError("Information expansion counters unavailable")
            novel = information["new_nodes"]
            if (information["searches"] != roots or information["tree_nodes"] != roots + novel
                    or novel != expansion["stops"] or novel > trajectories):
                raise RuntimeError("Information expansion violated one-new-node frontier")
            fresh = information["new_nodes_with_policy"]
            if not joint <= fresh <= novel or (expansion_mode == 3 and joint != fresh):
                raise RuntimeError("Joint policies and novel nodes disagree")
            if priors != sum(information[k] for k in ("root_policy_calls", "new_nodes_with_policy",
                                                     "policy_on_known_nodes", "policy_on_forced_menus")):
                raise RuntimeError("Information expansion policy accounting mismatch")
        if expansion_mode == 1 and joint != expansion["stops"]:
            raise RuntimeError("Actor expansion missed a joint backup")
        if expansion_mode in (2, 4) and expansion["opponent_joint"]:
            raise RuntimeError("Root-view expansion used opponent value")
        if expansion_mode < 3 and priors > roots + expansion["stops"]:
            raise RuntimeError("More than one internal policy evaluation per expansion")
    elif any(expansion.values()):
        raise RuntimeError("Expansion leaked into settled search")
    if expansion_mode < 3 and information and any(information.values()):
        raise RuntimeError("Information expansion leaked into legacy search")
    value_only = values - joint
    if memo_mode and memo["requests"] != value_only:
        raise RuntimeError(f"Memo requests {memo['requests']} differ from logical separate values {value_only}; {work=}, {expansion=}")
    if not memo_mode and any(memo[k] for k in p44.NAMES):
        raise RuntimeError("Memo leaked into uncached search")
    # Verified hits recompute the forward; they only save calls in the timed lanes.
    physical_values = value_only - memo["hits"] + memo["verified"]
    if physical_values < 0:
        raise RuntimeError("Negative physical value count")
    saved = 0
    if profile.startswith("infoset-cache"):
        if information_cache is None:
            raise RuntimeError("Information cache counters unavailable")
        ic = information_cache
        if (ic["requests"] != priors or ic["failures"] or not 0 <= ic["verified"] <= ic["hits"] <= ic["requests"]
                or ic["hits"]+ic["input_mismatches"]+ic["stores"]+ic["capacity_bypasses"] != ic["requests"]):
            raise RuntimeError(f"Invalid information cache accounting: {ic}")
        saved = ic["hits"]-ic["verified"]
        if CACHE_MISMATCH_NAMES[0] in ic and sum(ic[k] for k in CACHE_MISMATCH_NAMES)!=ic["input_mismatches"]:
            raise RuntimeError("Input mismatch categories disagree with cache misses")
    elif information_cache and any(information_cache.values()):
        raise RuntimeError("Information cache leaked into legacy profile")
    physical_policies = priors-saved
    return dict(roots=roots, trajectories=trajectories, policy_calls=priors,
                physical_policy_calls=physical_policies, information_cache=information_cache,
                logical_values=values, physical_value_only_calls=physical_values,
                physical_search_forwards=physical_policies+physical_values,
                policy_per_root=priors/roots, physical_value_per_root=physical_values/roots,
                physical_forwards_per_root=(physical_policies+physical_values)/roots,
                memo=memo, expansion=expansion, information_expansion=information if expansion_mode >= 3 else None)


def collect_lane(dll, model, rosters, specs, args, label, progress, reference=None, verify=False, on_raw=lambda _r: None):
    profile, budget = parse_lane(label, args.iterations)
    cfg = copy(args)
    cfg.iterations = budget
    configure(dll, model, profile, verify)
    result = reuse.lane(dll, model, specs, rosters, cfg, progress, reference)
    result["profile"] = profile
    result["iterations"] = budget
    result["scope"] = PROFILES[profile]
    result["raw_counters"] = dict(native=search_totals(dll,model),memo=p44.stats(dll,model),
                                  expansion=expansion_stats(dll,model), information=information_stats(dll,model),
                                  information_cache=information_cache_stats(dll,model))
    on_raw(result)  # persist a completed lane before checking counters
    raw = result["raw_counters"]
    native = raw["native"]
    accounting = collection_accounting(result,native)
    result["inference"] = summarize_work(native,native["searches"],native["trajectories"],
                                        raw["memo"],raw["expansion"],profile,raw["information"],raw["information_cache"])
    result["inference"].update(accounting)
    if verify:
        m = result["inference"]["memo"]
        if not m["hits"] or m["verified"] != m["hits"]:
            raise RuntimeError("Memo verification not exercised")
    return result


def screen(dll, model, rosters, pairs, args, state, save):
    specs = [dict(colors=list(p), seed=args.seed+1000*i+j, starter=j%2)
             for i,p in enumerate(pairs) for j in range(args.games_per_matchup)]
    for label in args.screen_lanes:
        profile, budget = parse_lane(label, args.iterations)
        # Exact same seed, weights, policy scope and iteration count.
        reference_label = {"full-memo": "full", "root-memo": "root-full",
                           "expansion": "expansion-no-memo"}.get(profile)
        reference = next((r["results"] for r in state["screen"].values()
                          if r["profile"] == reference_label and r["iterations"] == budget), None)
        save("screen-"+label, progress=[],partial_screen=dict(label=label,games=[]))
        def progress(r):
            state["progress"].append(r["spec"])
            state["partial_screen"]["games"].append(r)
            print(label, len(state["progress"]), "/", len(specs), r["report"]["status"], flush=True)
            save("screen-"+label)
        def on_raw(r):
            save("screen-"+label,partial_screen=dict(label=label,raw_lane=r))
        result = collect_lane(dll, model, rosters, specs, args, label, progress, reference,on_raw=on_raw)
        result["exact_reference_checked"] = reference is not None
        state["screen"][label] = result
        save("screen-"+label,partial_screen=None)
        write_screen_comparison(args,state,save,complete=False)
    write_screen_comparison(args,state,save,complete=True)
    print(json.dumps(state["comparison"], indent=2), flush=True)


def write_screen_comparison(args,state,save,complete):
    comparison = {}
    base = state["screen"].get("full")
    for label,r in state["screen"].items():
        inf = r["inference"]
        comparison[label] = dict(iterations=r["iterations"], attempts_per_minute=r["games_per_minute"],
            completed_games_per_minute=60*(r["statuses"]["win"]+r["statuses"]["draw"])/r["seconds"],
            roots_per_second=inf["roots"]/r["seconds"],
            trajectories_per_second=inf["trajectories"]/r["seconds"],
            wall_speedup_vs_full=base["seconds"]/r["seconds"] if base else None,
            statuses=r["statuses"], **inf)
    state["comparison"] = comparison
    save("screen-complete" if complete else state["phase"])
    p37.write_json(args.output/"screen-comparison.json", dict(status="complete" if complete else "partial",
        library_sha256=state["library_sha256"],model_sha256=state["model_sha256"],
        seed=state["seed"],budget=state["budget"],limits=state["limits"],
        jobs=state["jobs"],precision=state["precision"],reuse=state["reuse"],
        matchups=state["matchups"],games_per_matchup=state["games_per_matchup"],
        exact_reference_checked={k:r["exact_reference_checked"] for k,r in state["screen"].items()},
        comparison=comparison,warnings=state["warnings"]))


def arena_lane(dll, candidate, opponent, rosters, pairs, args, label, state, save):
    profile, budget = parse_lane(label, args.iterations)
    cfg = copy(args)
    cfg.candidate, cfg.candidate_iterations = profile, budget
    # In P44 full-memo had identical predictions; use that strong baseline
    # for compute comparisons, rather than handicapping it with redundant calls.
    configure(dll, candidate, profile)
    configure(dll, opponent, args.opponent)
    schedule = arena.schedule(pairs, args.seed+10000000, args.arena_pairs, args.mirror_pairs)
    mirrors = {}
    for side in ("opponent", "candidate"):
        cohort = [s for s in schedule if s["lane"]=="mirror-"+side]
        if side=="opponent":
            results = [p44.arena_game(dll, candidate, opponent, rosters, s, cfg, True) for s in cohort]
        else:
            results = [p44.arena_game(dll, candidate, candidate, rosters, s, cfg, True, True) for s in cohort]
        mirrors[side] = arena.mirror_summary(results)
    configure(dll, candidate, profile)
    configure(dll, opponent, args.opponent)
    trials = [s for s in schedule if s["lane"]=="arena"]
    results = []
    save("arena-"+label, progress=[], partial_arena=[])
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(p44.arena_game, dll, candidate, opponent, rosters, s, cfg) for s in trials]
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            state["progress"].append(r["spec"])
            state["partial_arena"].append(r)
            print(label, len(results), "/", len(trials), r["outcome"], flush=True)
            save("arena-"+label)
    result = arena.arena_summary(results)
    result["wall_seconds"] = perf_counter()-start
    result["controls"] = mirrors
    result["candidate_profile"] = profile
    result["iterations"] = [budget,args.iterations]
    result["opponent_profile"] = args.opponent
    result["inference"] = {}
    raw = {role:dict(native=search_totals(dll,m),memo=p44.stats(dll,m),expansion=expansion_stats(dll,m),
                    information=information_stats(dll,m),information_cache=information_cache_stats(dll,m))
           for role,m in (("candidate",candidate),("opponent",opponent))}
    save("arena-"+label,partial_arena_counters=raw)
    for role,model,name in (("candidate",candidate,profile),("opponent",opponent,args.opponent)):
        w = result["work"][role]
        counters=raw[role]
        native=counters["native"]
        validate_totals(native,w["searches"],w["trajectories"])
        if any(native[k]!=w[k] for k in ("neural_priors","neural_values")):
            raise RuntimeError(f"Arena decision observer differs from search work: {native=}, {w=}")
        result["inference"][role] = summarize_work(native,native["searches"],native["trajectories"],
            counters["memo"],counters["expansion"],name,counters["information"],counters["information_cache"])
        result["inference"][role]["native_search_work"]=native
    # This is an observed mean over different searches, not matched-state timing.
    ratio = result["work"]["candidate_to_opponent_search_time_ratio"]
    result["mean_search_time_ratio"] = ratio
    result["within_20pct_mean_time"] = ratio is not None and .8<=ratio<=1.2
    state["arenas"][label] = dict(summary=result, games=sorted(results,key=lambda r:r["spec"]["id"]))
    save("arena-"+label, partial_arena=[],partial_arena_counters=None)
    p37.write_json(args.output/"arena-comparison.json",dict(
        library_sha256=state["library_sha256"],model_sha256=state["model_sha256"],
        seed=state["arena_seed"],budget=state["budget"],limits=state["limits"],
        jobs=state["jobs"],precision=state["precision"],reuse=state["reuse"],
        matchups=state["matchups"],arena_pairs=state["arena_pairs"],
        opponent=state["opponent"],lanes={k:r["summary"] for k,r in state["arenas"].items()},
        warnings=state["warnings"]))
    print(json.dumps(dict(lane=label, arena=result),indent=2),flush=True)


def run(args):
    dll = model = other = None
    path = args.output/"summary.json"
    state = dict(version=2,status="running",phase="loading",screen={},arenas={},
        library_sha256=p37.digest(args.library),model_sha256=p37.digest(args.model),
        script_sha256=p37.digest(__file__),seed=args.seed,arena_seed=args.seed+10000000,
        budget=[args.worlds,args.iterations,args.depth,args.settlement],limits=[args.turn_limit,args.decision_limit],
        precision=args.precision,reuse=args.reuse,jobs=args.jobs,screen_lanes=args.screen_lanes,
        arena_lanes=args.arena_lanes,opponent=args.opponent,matchups=args.matchups,
        games_per_matchup=args.games_per_matchup,arena_pairs=args.arena_pairs,
        mirror_pairs=args.mirror_pairs,export_stride=args.export_stride,
        warnings=[
            "Iteration budget is total across worlds, never per world.",
            "Expansion stops before the first newly scored internal physical menu, not at a globally new information set.",
            "Expansion can stop before settlement; actor value is signed to root. Root-view lane uses a separate opponent-node value.",
            "Bounded menu cache exhaustion rejects expansion rather than silently repeating an unretained expansion.",
            "Physical search forwards exclude observer/export-only encoding and diagnostic calls; joint value counted once.",
            "P45a counts all successful native searches, including canonical singleton roots skipped by training observer.",
            "Training screen includes observer overhead, not shard I/O. Arena wall includes Python reporting.",
            "Different budgets are not inherently equal time. Mean native search times are measured on different positions.",
            "Full-memo is the default arena opponent; same teacher, no root noise, no heuristic fallbacks.",
            "Inconclusive win intervals do not establish noninferiority. Caps have unknown outcomes.",
            "Multiple candidate lanes are exploratory; confirm a selected lane on fresh seeds."
        ])
    def save(phase, **updates):
        state.update(phase=phase,**updates)
        p37.write_json(path,state)
    try:
        save("loading")
        dll = bind(args.library)
        model = p44.load(dll,args)
        pairs = [tuple(p.split("/")) for p in args.matchups]
        rosters = p37.roster_ids(dll,args.rosters,sorted({c for p in pairs for c in p}))
        state["rosters"] = rosters
        if args.phase in ("screen","all"):
            screen(dll,model,rosters,pairs,args,state,save)
        if args.phase in ("arena","all"):
            other = p44.load(dll,args)
            for label in args.arena_lanes:
                arena_lane(dll,model,other,rosters,pairs,args,label,state,save)
        save("complete",status="complete")
    except Exception as exc:
        save(state["phase"],status="failed",error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        if other: dll.cards_pooled_model_destroy(other)
        if model: dll.cards_pooled_model_destroy(model)


def supervise(args):
    path = args.output/"summary.json"
    if path.exists():
        raise ValueError("Choose a fresh output directory")
    p37.write_json(path,dict(status="running",phase="starting"))
    proc = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"])
    try:
        code = proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
        if proc.poll() is None: proc.kill()
        proc.wait()
        s = p37.read_json(path)
        s["status"] = "timeout" if isinstance(exc,subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(path,s)
        raise SystemExit(124 if isinstance(exc,subprocess.TimeoutExpired) else 130)
    if code:
        s = p37.read_json(path)
        if s["status"] == "running":
            s.update(status="failed",worker_exit_code=code)
            p37.write_json(path,s)
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"): parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--rosters",type=Path)
    parser.add_argument("--matchups",nargs="+",choices=["/".join(x) for x in p37.PAIRINGS],
                        default=["/".join(x) for x in p37.PAIRINGS])
    parser.add_argument("--screen-lanes",nargs="+",default=list(DEFAULT_LANES))
    parser.add_argument("--arena-lanes",nargs="+",default=list(DEFAULT_ARENA))
    parser.add_argument("--opponent",choices=("full","full-memo"),default="full-memo")
    parser.add_argument("--phase",choices=("screen","arena","all"),default="screen")
    parser.add_argument("--precision",choices=(0,1,2),type=int,default=2)
    parser.add_argument("--reuse",choices=(0,1,2),type=int,default=1)
    for name,default in (("worlds",4),("iterations",128),("depth",12),("settlement",8),
        ("turn-limit",50),("decision-limit",8000),("jobs",4),("seed",4272000000),
        ("games-per-matchup",1),("arena-pairs",3),("mirror-pairs",1),
        ("export-stride",8),("timeout-seconds",3600)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.mode=11; args.root_noise=0.; args.move_temperature=0.; args.temperature_turns=0; args.tiered=False
    try:
        budgets=[parse_lane(l,args.iterations)[1] for l in args.screen_lanes+args.arena_lanes]
        if not (1<=args.worlds<=min(64,args.iterations,*budgets) and args.iterations<=4096
            and 1<=args.depth<=64 and 0<=args.settlement<=64
            and 1<=args.turn_limit<=100 and 1<=args.decision_limit<=8000
            and 1<=args.jobs<=32 and 1<=args.games_per_matchup<=20 and 1<=args.arena_pairs<=20
            and 1<=args.mirror_pairs<=len(args.matchups)
            and 0<=args.seed<2**32-12000000 and 1<=args.export_stride<=1024 and args.timeout_seconds>=5
            and all(len(set(xs))==len(xs) for xs in (args.matchups,args.screen_lanes,args.arena_lanes))):
            raise ValueError("Invalid experiment settings")
    except ValueError as exc:
        parser.error(str(exc))
    (run if args.worker else supervise)(args)


if __name__=="__main__":
    main()
