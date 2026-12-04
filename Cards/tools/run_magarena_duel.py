"""Play Cards IS-MCTS against an original non-cheating Magarena AI."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter_ns

from xmage_duel import LIBRARY, ChoiceSearchWork, NativeSearch, TreeSearchWork, decide, load_deck


HOST = Path(__file__).resolve().with_name("magarena") / "CardsDuel.java"
MCTS_WORK = re.compile(r"^MCTS_WORK target=(\d+) cache=(true|false) tree=(\d+) forced=(\d+) rollout=(\d+)$", re.MULTILINE)
MCTS_CACHE = re.compile(r"^MCTS cached=(\d+)$", re.MULTILINE)
OPPONENTS = {"minimax": "MMAB", "mcts": "MCTS", "vegas": "VEGAS"}
MCTS_SAMPLE = re.compile(r"^MCTS cheat=(false|true).*\bsims=(\d+) time=(\d+)$", re.MULTILINE)


def compile_host(args, runtime, output):
    classpath = os.pathsep.join((str(runtime / "Magarena.jar"), str(runtime / "lib/*")))
    classes = output / "classes"
    classes.mkdir()
    with (output / "compile.log").open("x", encoding="utf-8") as build_log:
        sources = [str(HOST)]
        count_choices = getattr(args, "choice_telemetry", False)
        if count_choices:
            sources.append(str(HOST.with_name("MctsWork.java")))
        subprocess.run([args.javac, "--release", "8", "-cp", classpath, "-d", str(classes), *sources],
                       stdout=build_log, stderr=subprocess.STDOUT, check=True)
        classpath = os.pathsep.join((str(classes), classpath))
        if count_choices:
            subprocess.run([args.java, "-cp", classpath, "magic.ai.MctsWork", str(classes)],
                           stdout=build_log, stderr=subprocess.STDOUT, check=True)
    return classpath


def play(args, search, rosters, runtime, output, classpath):
    decks = ["\n".join(roster.elements()) for roster in rosters]
    telemetry = getattr(args, "magarena_telemetry", False)
    mcts_log = output / "magarena-mcts.log"
    vm_options = [f"-Dgame.log={mcts_log}"] if telemetry else []
    choice_budget = getattr(args, "choice_budget", 0)
    magarena_cache = getattr(args, "magarena_cache", True)
    if search.track_choices:
        vm_options.append(f"-Dcards.mcts.choiceBudget={choice_budget}")
        if not magarena_cache:
            vm_options.append("-Dcards.mcts.disableCache=true")
    command = [args.java, "-Xmx768m", "-Djava.awt.headless=true", *vm_options, "-cp", classpath, "magic.model.choice.CardsDuel",
               *decks, OPPONENTS[args.opponent], str(args.level), str(args.seed), str(int(args.start == "cpu")),
               str(args.threads), str(int(search.track_work))]
    with (output / "magarena.log").open("x", encoding="utf-8") as runtime_log, \
            (output / "decisions.jsonl").open("x", encoding="utf-8") as log, \
            subprocess.Popen(command, cwd=runtime, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=runtime_log, encoding="utf-8") as game:
        try:
            requests = 0
            decisions = cards_ns = trajectories = neural_priors = neural_values = 0
            tree_fields = tuple(name for name, _ in TreeSearchWork._fields_) if search.track_tree_work else ()
            tree_totals = dict.fromkeys(tree_fields, 0)
            choice_fields = tuple(name for name, _ in ChoiceSearchWork._fields_) if search.track_choices else ()
            choice_totals = dict.fromkeys(choice_fields, 0)
            choice_counts = []
            for line in game.stdout:
                message = json.loads(line)
                if message["type"] == "result":
                    if game.wait() or not requests or not message["opponent_decisions"]:
                        raise RuntimeError("Magarena did not complete a duel with both agents.")
                    opponent_work = {}
                    if telemetry:
                        game_log = mcts_log.read_text(encoding="utf-8")
                        rows = MCTS_SAMPLE.findall(game_log)
                        if not rows or any(cheat != "false" for cheat, _, _ in rows):
                            raise RuntimeError("Missing non-cheating Magarena MCTS telemetry.")
                        opponent_work = dict(magarena_tree_updates=[int(sims) for _, sims, _ in rows],
                                             magarena_search_ms=[int(ms) for _, _, ms in rows])
                    if choice_fields:
                        counts = MCTS_WORK.findall((output / "magarena.log").read_text(encoding="utf-8"))
                        if len(counts) != len(opponent_work["magarena_tree_updates"]):
                            raise RuntimeError("Magarena choice counts do not match its logged searches.")
                        if any(int(row[0]) != choice_budget for row in counts):
                            raise RuntimeError("Magarena did not receive the requested choice budget.")
                        cached = list(map(int, MCTS_CACHE.findall(game_log)))
                        if (len(cached) != len(counts) or any((row[1] == "true") != magarena_cache for row in counts)
                                or (not magarena_cache and any(cached))):
                            raise RuntimeError("Magarena cache telemetry differs from the requested cache policy.")
                        opponent_work["magarena_choice_work"] = [
                            dict(zip(choice_fields, map(int, row[2:]))) for row in counts
                        ]
                        opponent_work["magarena_cached_visits"] = cached
                    return {**message, **opponent_work, "opponent": args.opponent, "level": args.level, "seed": args.seed,
                            "start": args.start, "searches": requests, "worlds": args.worlds,
                            "iterations": args.iterations, "depth": args.depth, "threads": args.threads,
                            "cards_backend": args.cards_backend, "cards_time_ms": args.cards_time_ms,
                            "cards_search_decisions": decisions, "cards_search_ns": cards_ns,
                            "trajectories": trajectories, "neural_priors": neural_priors, "neural_values": neural_values,
                            **({"cards_tree_work": tree_totals} if tree_fields else {}),
                            **({"cards_choice_work": choice_totals, "cards_simulated_choices": choice_counts,
                                "choice_budget": choice_budget, "cards_frontier_expansions": search.frontier_expansions,
                                "magarena_cache": magarena_cache} if choice_fields else {})}
                if message["type"] != "decision":
                    raise ValueError(f"Unknown Magarena message: {message['type']}")
                request = message["request"]
                started = perf_counter_ns()
                try:
                    mode, action = decide(search, request, rosters, (args.seed + requests) % (1 << 32))
                except (KeyError, TypeError, ValueError) as error:
                    print(json.dumps({"error": str(error), "request": request}), file=log, flush=True)
                    raise
                elapsed = perf_counter_ns() - started
                entry = {"mode": mode, "action": action, "context": request["context"], "decision_ns": elapsed}
                if mode == "search":
                    decisions += 1
                    cards_ns += elapsed
                    work = {key: getattr(search.work, key) for key in ("trajectories", "neural_priors", "neural_values")}
                    entry.update(work)
                    for key in tree_fields:
                        entry[key] = getattr(search.work, key)
                        tree_totals[key] += entry[key]
                    for key in choice_fields:
                        entry[key] = getattr(search.work, key)
                        choice_totals[key] += entry[key]
                    if choice_fields:
                        choice_counts.append(sum(entry[key] for key in choice_fields))
                    if tree_fields and (entry["tree_updates"] != entry["trajectories"] + entry["deadline_stops"]
                                        or entry["rollout_calls"] > entry["trajectories"]):
                        raise RuntimeError("Invalid native tree update counts.")
                    trajectories += work["trajectories"]
                    neural_priors += work["neural_priors"]
                    neural_values += work["neural_values"]
                print(json.dumps(entry), file=log, flush=True)
                game.stdin.write(json.dumps(action) + "\n")
                game.stdin.flush()
                requests += 1
            raise RuntimeError(f"Magarena ended without a result (exit {game.wait()}).")
        finally:
            if game.poll() is None:
                game.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magarena", type=Path, required=True, help="directory with Magarena.jar and lib")
    parser.add_argument("--decks", type=Path, nargs=2, required=True, metavar=("OURS", "OPPONENT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opponent", choices=OPPONENTS, default="minimax")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--start", choices=("cards", "cpu"), default="cards")
    parser.add_argument("--java", default="java", help="Java 8 executable for the official Magarena 1.96 runtime")
    parser.add_argument("--javac", default="javac", help="JDK 9+ compiler with --release 8 support")
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cards-backend", choices=("ismcts", "uct-uniform"), default="ismcts")
    parser.add_argument("--cards-time-ms", type=int, default=0, help="time budget per projected decision, or zero for fixed iterations")
    parser.add_argument("--magarena-telemetry", action="store_true", help="record Magarena MCTS tree updates")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--depth", type=int, default=16)
    args = parser.parse_args()
    if (not 1 <= args.worlds <= min(64, args.iterations) or args.iterations > 1_000_000 or not 1 <= args.depth <= 128
            or not 1 <= args.level <= 10 or not 1 <= args.threads <= 64 or not 1 <= args.seed < 2**31
            or not 0 <= args.cards_time_ms <= 60000):
        parser.error("invalid Magarena level, thread count, seed or search budget")
    if args.model and args.cards_backend == "uct-uniform":
        parser.error("UCT with uniform rollouts does not use a model")
    if args.magarena_telemetry and args.opponent != "mcts":
        parser.error("Magarena telemetry requires --opponent mcts")
    try:
        runtime = args.magarena.resolve(strict=True)
        if not (runtime / "Magarena.jar").is_file() or not (runtime / "lib").is_dir():
            raise ValueError("Choose the extracted Magarena 1.96 distribution.")
        args.java, args.javac = shutil.which(args.java), shutil.which(args.javac)
        if not args.java or not args.javac:
            raise ValueError("Both java and javac executables are required.")
        rosters = tuple(load_deck(deck) for deck in args.decks)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        classpath = compile_host(args, runtime, output)
        search = NativeSearch(args.library, args.model, False, args.cards_backend, args.worlds, args.iterations,
                              args.depth, args.cards_time_ms)
        try:
            result = play(args, search, rosters, runtime, output, classpath)
            formatted = json.dumps(result, indent=2)
            (output / "result.json").write_text(formatted + "\n", encoding="utf-8")
            print(formatted)
        finally:
            search.close()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not run Magarena: {error}\nSee {args.output} for logs.\n")


if __name__ == "__main__":
    main()
