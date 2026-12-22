"""P41: exact board-projection reuse, without changing the model or search.

Verify identical value, hidden state and policy logits against the uncached
forward at the same precision. Then replay identical live games with bounded
time and compare full action traces, reports and work counts.
"""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import benchmark_batched_inference as bench
import sparse_inference_replay as replay

p37 = bench.p37
NAMES = {0: "uncached", 1: "entity", 2: "entity-relation-requirement", 3: "entity-requirement"}
COUNTERS = ("calls", "boards", "entity_queries", "entity_hits",
            "relation_queries", "relation_hits", "requirement_queries", "requirement_hits",
            "entity_cross", "relation_cross", "requirement_cross", "evictions",
            "verified_boards", "verified_chunks", "verify_failures",
            "state_ns", "action_ns", "forward_ns")


def bind(path):
    dll = bench.bind(path)
    replay.bind(dll)
    dll.cards_native_model_set_incremental.argtypes = (c.c_void_p, c.c_int, c.c_uint64, c.c_int)
    dll.cards_native_model_set_incremental.restype = c.c_int
    dll.cards_native_model_incremental_stats.argtypes = (c.c_void_p, c.POINTER(c.c_uint64), c.c_size_t)
    dll.cards_native_model_incremental_stats.restype = c.c_int
    return dll


def configure(dll, model, mode, verify=0, measure=True):
    if hasattr(dll,"cards_native_model_configure_reuse"):
        # A P43 production model can load with both caches enabled.
        clear=dll.cards_native_model_configure_reuse
        clear.argtypes=(c.c_void_p,c.c_int,c.c_int,c.c_uint64)
        clear.restype=c.c_int
        if not clear(model,0,0,0):
            raise RuntimeError("Could not clear default reuse profile")
    if not dll.cards_native_model_set_incremental(model, mode, verify, int(measure)):
        raise RuntimeError(f"Incremental mode {mode} rejected")


def stats(dll, model):
    raw = (c.c_uint64 * len(COUNTERS))()
    if not dll.cards_native_model_incremental_stats(model, raw, len(raw)):
        raise RuntimeError("Counter ABI mismatch")
    result = dict(zip(COUNTERS, raw))
    for prefix in ("entity", "relation", "requirement"):
        queries = result[prefix + "_queries"]
        result[prefix + "_hit_rate"] = result[prefix + "_hits"] / queries if queries else None
        result[prefix + "_cross_board_rate"] = result[prefix + "_cross"] / queries if queries else None
    return result


def same_games(a, b):
    # Durations must not enter the equivalence control.
    def signature(r):
        return r["spec"], r["report"], r["action_trace"], {
            k: v for k, v in r["work"].items() if k != "search_ns"}
    return len(a) == len(b) and all(signature(x) == signature(y) for x, y in zip(a, b))


def verify_mode(dll, model, specs, rosters, args, mode, baseline=None):
    configure(dll, model, mode, args.verify_boards)
    results = bench.lane(dll, model, specs, rosters, args, args.turn_limit, args.jobs)
    counters = stats(dll, model)
    if counters["verify_failures"] or not counters["verified_boards"] or not counters["entity_cross"]:
        raise RuntimeError(f"Verification unexercised or failed: {counters}")
    if baseline is not None and not same_games(baseline["results"], results["results"]):
        raise RuntimeError(f"Verification games diverged in mode {mode}")
    # Stop rather than silently accepting a short validation sample.
    if counters["verified_boards"] < args.verify_boards:
        raise RuntimeError(f"Only {counters['verified_boards']} verified boards; reduce --verify-boards or add games")
    return counters


def child(args):
    dll, model = None, None
    path = args.output / "summary.json"
    state = dict(version=1, status="running", phase="loading",
                 budget=[args.worlds, args.iterations, args.depth, args.settlement],
                 limits=[args.turn_limit, args.decision_limit], jobs=args.jobs,
                 seed=args.seed, precision=args.precision, mode=args.mode,
                 repetitions=args.repeats, library_sha256=p37.digest(args.library),
                 model_sha256=p37.digest(args.model), verification={}, lanes={},
                 warning="Timings include instrumentation. Exact equality is required only within the selected precision.")
    def save(phase, **updates):
        state.update(phase=phase, **updates)
        p37.write_json(path, state)
    try:
        save("loading")
        dll = bind(args.library)
        model = dll.cards_pooled_model_load(str(args.model.resolve()).encode())
        if not model or dll.cards_native_model_schema(model) != 5:
            raise RuntimeError("Expected a schema-5 model")
        if not dll.cards_native_model_set_mixed_projection(model, args.precision):
            raise RuntimeError("Precision rejected (mode 1/2 requires schema-5 H32 and AVX2)")
        pairings = [tuple(x.split("/")) for x in args.matchups]
        rosters = p37.roster_ids(dll, args.rosters, sorted({x for p in pairings for x in p}))
        specs = [dict(colors=list(pair), seed=args.seed+1000*i+j, starter=j%2)
                 for i, pair in enumerate(pairings) for j in range(args.games_per_matchup)]
        state["specs"] = specs
        # Run uncached validation games, then verify every chunk of the first
        # N boards for each variant and compare the entire game traces.
        save("verification-reference")
        configure(dll, model, 0)
        reference = bench.lane(dll, model, specs, rosters, args, args.turn_limit, args.jobs)
        for mode in args.cache_modes:
            if mode == 0:
                continue
            save("verification-" + NAMES[mode])
            counters = verify_mode(dll, model, specs, rosters, args, mode, reference)
            state["verification"][NAMES[mode]] = counters
            print("Exact verification:", NAMES[mode], json.dumps(counters), flush=True)
            save("verification-" + NAMES[mode])
        # Rotation avoids always running a variant after the same predecessor.
        # All performance games run without duplicate reference projections.
        for r in range(args.repeats):
            offset = (r // 2) % len(args.cache_modes)
            order = args.cache_modes[offset:] + args.cache_modes[:offset]
            if r % 2:
                order = list(reversed(order))
            for mode in order:
                name = NAMES[mode]
                save(f"timing-{r+1}-{name}")
                configure(dll, model, mode)
                lane = bench.lane(dll, model, specs, rosters, args, args.turn_limit, args.jobs)
                if not same_games(reference["results"], lane["results"]):
                    raise RuntimeError(f"Timed games diverged in mode {mode}")
                lane["counters"] = stats(dll, model)
                if not lane["counters"]["boards"] or (mode and not lane["counters"]["entity_cross"]):
                    raise RuntimeError(f"Timed mode {mode} did not exercise the intended path")
                state["lanes"].setdefault(name, []).append(lane)
                print("Timing:", name, "games/min", round(lane["games_per_minute"],3),
                      "forward ms", round(lane["counters"]["forward_ns"]/1e6,3), flush=True)
                save(f"timing-{r+1}-{name}")
        def totals(runs):
            return dict(seconds=sum(x["seconds"] for x in runs),
                        games=sum(x["games"] for x in runs),
                        search_ns=sum(x["work"]["search_ns"] for x in runs),
                        **{k:sum(x["counters"][k] for x in runs) for k in COUNTERS})
        baseline = totals(state["lanes"]["uncached"])
        state["comparison"] = {}
        for name, runs in state["lanes"].items():
            t = totals(runs)
            def speed(k):
                return baseline[k]/t[k] if t[k] else None
            state["comparison"][name] = dict(
                all_action_traces_reports_and_work_equal=True,
                wall_speedup=speed("seconds"), search_speedup=speed("search_ns"),
                forward_speedup=speed("forward_ns"), games_per_minute=60*t["games"]/t["seconds"],
                forward_share_of_search=t["forward_ns"]/t["search_ns"] if t["search_ns"] else None,
                cross_board_rates={p:t[p+"_cross"]/t[p+"_queries"] if t[p+"_queries"] else None
                                   for p in ("entity", "relation", "requirement")}, totals=t)
        save("complete", status="complete")
        print(json.dumps(state["comparison"], indent=2), flush=True)
    except Exception as exc:
        save(state["phase"], status="failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if model:
            dll.cards_pooled_model_destroy(model)


def supervise(args):
    path = args.output / "summary.json"
    if path.exists():
        raise ValueError("Choose a fresh output directory")
    p37.write_json(path, dict(version=1, status="running", phase="starting"))
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"], env=env)
    try:
        code = proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        partial = p37.read_json(path)
        partial["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(path, partial)
        print(f"Stopped child; partial report saved: {path}", flush=True)
        return
    if code:
        partial = p37.read_json(path)
        if partial.get("status") == "running":
            partial.update(status="failed", worker_exit_code=code)
            p37.write_json(path, partial)
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--rosters", type=Path)
    parser.add_argument("--matchups", nargs="+", choices=["/".join(x) for x in p37.PAIRINGS],
                        default=["white/blue", "blue/red", "red/green"])
    parser.add_argument("--precision", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--cache-modes", type=int, nargs="+", choices=tuple(NAMES), default=[0, 1, 2, 3])
    parser.add_argument("--mode", type=int, choices=(1, 4, 6), default=4)
    for name, default in (("worlds", 4), ("iterations", 128), ("depth", 12), ("settlement", 8),
                          ("turn-limit", 12), ("decision-limit", 8000), ("games-per-matchup", 1),
                          ("seed", 4201000000), ("jobs", 4), ("repeats", 1),
                          ("verify-boards", 512), ("timeout-seconds", 180)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (1 <= args.worlds <= min(64, args.iterations) and args.iterations <= 4096
            and 1 <= args.depth <= 64 and 0 <= args.settlement <= 64
            and 1 <= args.turn_limit <= 50 and 1 <= args.decision_limit <= 8000
            and 1 <= args.games_per_matchup <= 20 and 1 <= args.jobs <= 32
            and 1 <= args.repeats <= 8 and 1 <= args.verify_boards <= 100000
            and args.timeout_seconds >= 5 and 0 <= args.seed < 2**32-100000
            and 0 in args.cache_modes and len(set(args.cache_modes)) == len(args.cache_modes)
            and len(args.cache_modes) >= 2 and len(set(args.matchups)) == len(args.matchups)):
        parser.error("Invalid bounded experiment settings")
    (child if args.worker else supervise)(args)


if __name__ == "__main__":
    main()
