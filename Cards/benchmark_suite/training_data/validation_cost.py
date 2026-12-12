"""Compare bounded self-play with training and validation move selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import train_native as native


def measure(task):
    pair, seed, starter, open_lists, mode, exploration, turns = task
    game = native.create_game(pair, seed, starter, open_lists)
    agents = native.match_agents("teacher", 0)
    report = native._Report()
    decisions = []
    last = process_time()
    fields = ("turn", "phase", "decision", "actor", "options", "trajectories", "advances",
              "neural_priors", "neural_values", "history_attempts", "history_advances")

    @native.HISTORY_OBSERVER
    def observe(_, position, knowledge, pointer, history, flags):
        nonlocal last
        now = process_time()
        event = pointer.contents
        decisions.append(dict(cpu_since_previous_observer=now - last, action=event.action.kind,
                              **{name: getattr(event, name) for name in fields}))
        last = process_time()
        return 1

    started = perf_counter()
    cpu_start = process_time()
    ok = native.play_training_match(game, agents, report, observe, exploration, 3,
                                    (turns, native.COLLECTION_LIMITS[1]))
    if not ok or report.status not in range(4):
        raise RuntimeError(f"Native match failed for {pair}, seed {seed}, status {report.status}")
    return dict(matchup="/".join(pair), seed=seed, starter=starter, mode=mode,
                status=native.MATCH_OUTCOMES[report.status], turns=report.turn,
                cpu_seconds=process_time() - cpu_start, wall_seconds=perf_counter() - started,
                searches=sum(report.searches), trajectories=sum(report.trajectories),
                advances=sum(report.advances), decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="scaled learner run used to pin model and library")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True, help="shared game seeds for every condition")
    parser.add_argument("--turns", type=native.count_arg, default=24)
    parser.add_argument("--jobs", type=native.count_arg, default=4)
    args = parser.parse_args()
    root = args.run.resolve()
    data = root / "generation-001/data"
    config = json.loads((data / "dataset.json").read_text(encoding="utf-8"))
    run = json.loads((root / "state.json").read_text(encoding="utf-8"))
    library = Path(run["options"]["library"])
    teacher = Path(run["options"]["initial"]["model"])
    if native.digest(library) != config["native"] or native.digest(teacher) != config["teacher_sha256"]:
        raise ValueError("The engine or initial model differs from the collection")
    exploration = config["self_play_exploration"]
    modes = {
        "validation": None,
        "noise-only": {**exploration, "move_temperature": 0.0},
        "sampling-only": {**exploration, "root_noise": 0.0},
        "training": exploration,
    }
    tasks = [(pair, seed, seed % 2, config["open_lists"], mode, options, args.turns)
             for seed in args.seed for pair in (("white", "red"), ("white", "blue"))
             for mode, options in modes.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(budget=config["budget"], native=config["native"], teacher=config["teacher_sha256"],
                    seeds=args.seed, turn_limit=args.turns, exploration=modes, jobs=args.jobs)
    with (args.output / "settings.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    initargs = (library, data / "encoder-v4.pv", tuple(config["budget"]), True, config["teacher"],
                teacher, config["schema"])
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=native.initialize, initargs=initargs) as pool:
        futures = [pool.submit(measure, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            mode = row["mode"]
            name = row["matchup"].replace("/", "-")
            with (args.output / f'{name}-{row["seed"]}-{mode}.json').open("x", encoding="utf-8") as stream:
                json.dump(row, stream, indent=2)
            print(f'{row["matchup"]} {row["seed"]} {mode} '
                  f'{row["cpu_seconds"]:.2f} CPU s, {row["trajectories"]} trajectories, {row["status"]}', flush=True)


if __name__ == "__main__":
    main()
