"""Play paired native matches against a local JSON Lines agent process."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import perf_counter


CARDS = Path(__file__).resolve().parents[1]
NATIVE = CARDS / "artifacts/cpp-priority-build/Release/cards_native.exe"
STATUS = ("win", "draw", "turn_limit", "decision_limit", "aborted", "unsupported", "error")


@contextmanager
def child(command):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def exchange_agent_lines(agent, requests, replies):
    try:
        while (line := requests.get()) is not None:
            agent.stdin.write(line)
            agent.stdin.flush()
            reply = agent.stdout.readline()
            if not reply:
                break
            replies.put(reply)
    except (OSError, ValueError) as error:
        replies.put(error)
    finally:
        replies.put(None)


def request_choice(requests, replies, turn, timeout):
    requests.put(json.dumps(turn) + "\n")
    try:
        line = replies.get(timeout=timeout)
    except Empty as error:
        raise RuntimeError(f"Agent timed out on request {turn['id']} after {timeout:g}s.") from error
    if not isinstance(line, str):
        raise RuntimeError(f"Agent stopped replying on request {turn['id']}.")
    reply = json.loads(line)
    if not isinstance(reply, dict) or type(reply.get("id")) is not int or reply["id"] != turn["id"]:
        raise RuntimeError(f"Agent returned the wrong request id on request {turn['id']}.")
    choice = reply.get("choice")
    if type(choice) is not int or not 0 <= choice < len(turn["actions"]):
        raise RuntimeError(f"Agent returned an illegal choice on request {turn['id']}.")
    return choice


def native_command(args, seed, starting_seat, external_seat):
    backend = "ismcts-neural-prior" if args.prior_only else args.backend
    selection = "neural_puct" if args.model else "uct" if backend == "modular" else "heuristic_puct"
    command = [
        str(args.native), "--decks", *(str(path) for path in args.decks),
        "--external-seat", str(external_seat + 1), "--starting-player", str(starting_seat + 1),
        "--seed", str(seed), "--search", backend, "--selection", selection,
        "--worlds", str(args.worlds), "--iterations", str(args.iterations), "--depth", str(args.depth),
        "--settlement-steps", "8", "--max-turns", str(args.max_turns),
        "--max-decisions", str(args.max_decisions),
    ]
    if args.model:
        command.extend(("--model", str(args.model)))
    return command


def play(args, seed, starting_seat, external_seat):
    started = perf_counter()
    requests, agent_seconds = 0, 0.0
    with child(native_command(args, seed, starting_seat, external_seat)) as game, child(args.agent) as agent:
        input_lines, replies = Queue(), Queue()
        Thread(target=exchange_agent_lines, args=(agent, input_lines, replies), daemon=True).start()
        try:
            for line in game.stdout:
                event = json.loads(line)
                if event.get("version") != 1:
                    raise RuntimeError("Unsupported native protocol version.")
                if event["type"] == "result":
                    break
                if event["type"] != "decision" or event["actor"] != external_seat or event["id"] != requests:
                    raise RuntimeError("Unexpected native decision.")
                begin = perf_counter()
                choice = request_choice(input_lines, replies, event, args.timeout)
                agent_seconds += perf_counter() - begin
                requests += 1
                game.stdin.write(f"{choice}\n")
                game.stdin.flush()
            else:
                raise RuntimeError(f"Native game ended without a result (exit {game.wait()}).")
        finally:
            input_lines.put(None)
        status = STATUS[event["status"]]
        if game.wait() or status in ("unsupported", "aborted", "error") or event["requests"] != requests:
            raise RuntimeError(f"Native match reported {status} after {requests} agent requests.")

    outcome = status
    if status == "win":
        outcome = "native" if event["lost_players"] & (1 << external_seat) else "external"
    return dict(seed=seed, starting_seat=starting_seat, external_seat=external_seat, outcome=outcome,
                turns=event["turn"], decisions=event["decisions"], native_searches=event["native_searches"],
                requests=requests, agent_seconds=agent_seconds, seconds=perf_counter() - started)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--decks", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=positive, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--backend", choices=("ismcts", "modular"), default="ismcts")
    parser.add_argument("--model", type=Path, help="native policy/value checkpoint")
    parser.add_argument("--prior-only", action="store_true", help="use only the native model's policy head")
    parser.add_argument("--worlds", type=positive, default=4)
    parser.add_argument("--iterations", type=positive, default=128)
    parser.add_argument("--depth", type=positive, default=8)
    parser.add_argument("--max-turns", type=positive, default=100)
    parser.add_argument("--max-decisions", type=positive, default=8000)
    parser.add_argument("--timeout", type=positive, default=90, help="external response deadline in seconds")
    parser.add_argument("--agent", nargs=argparse.REMAINDER, required=True, help="agent command and arguments, last")
    args = parser.parse_args()
    if not args.agent or (args.prior_only and not args.model) or (args.backend == "modular" and args.model):
        parser.error("provide an agent command; --prior-only requires --model for IS-MCTS")
    if not 0 <= args.seed <= 2**32 - args.pairs:
        parser.error("paired game seeds must fit in uint32")
    if args.worlds > min(64, args.iterations) or args.iterations > 1_000_000 or args.depth > 128:
        parser.error("invalid native search budget")
    for path in (args.native, *args.decks, *([args.model] if args.model else [])):
        if not path.is_file():
            parser.error(f"file not found: {path}")

    # Keep interrupted runs inspectable and avoid mixing results from different configurations.
    args.output.mkdir(parents=True, exist_ok=True)
    outcomes = Counter()
    paired_points = completed_pairs = 0
    points = {"native": 1, "draw": .5, "external": 0}
    seed, external_seat = args.seed, 0
    try:
        with (args.output / "games.jsonl").open("x", encoding="utf-8") as log:
            for index in range(args.pairs):
                seed = args.seed + index
                pair = []
                for external_seat in (index % 2, 1 - index % 2):
                    game = play(args, seed, index % 2, external_seat)
                    print(json.dumps(game), file=log, flush=True)
                    outcomes[game["outcome"]] += 1
                    pair.append(game["outcome"])
                if all(result in points for result in pair):
                    completed_pairs += 1
                    paired_points += sum(points[result] for result in pair)
                print(f"Pair {index + 1}/{args.pairs}: {' / '.join(pair)}", flush=True)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Match failed (seed {seed}, external seat {external_seat + 1}): {error}\n")
    summary = dict(outcomes=dict(outcomes), completed_pairs=completed_pairs, requested_pairs=args.pairs,
                   native_paired_score=paired_points / (2 * completed_pairs) if completed_pairs else None,
                   seed=args.seed, decks=[str(path) for path in args.decks], backend=args.backend,
                   model=str(args.model) if args.model else None, prior_only=args.prior_only,
                   native=str(args.native), agent=args.agent, worlds=args.worlds, iterations=args.iterations,
                   depth=args.depth, max_turns=args.max_turns, max_decisions=args.max_decisions,
                   external_timeout=args.timeout)
    formatted = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
