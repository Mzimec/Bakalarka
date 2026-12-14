"""Compare leaf scores on identical live roots with known terminal outcomes."""

import argparse
import ctypes as c
import json
from pathlib import Path
from statistics import mean

from learning_curve import native
from evaluate_native_prior import BOUNDED_PRIOR, PREGAME


def summarize(rows, names):
    result = {}
    for name in names:
        predictions = [((row["values"][name] + 1) / 2, (row["terminal"] + 1) / 2) for row in rows]
        buckets = [[(p, t) for p, t in predictions if min(9, int(p * 10)) == i] for i in range(10)]
        result[name] = dict(positions=len(predictions), games=len({row["seed"] for row in rows}),
                            brier=mean((p - t) ** 2 for p, t in predictions),
                            predicted_score=mean(p for p, _ in predictions), observed_score=mean(t for _, t in predictions),
                            saturated=mean(abs(row["values"][name]) >= .99 for row in rows),
                            calibration=[dict(bin=i, count=len(group), predicted=mean(p for p, _ in group),
                                              observed=mean(t for _, t in group)) for i, group in enumerate(buckets) if group])
    return result


def run(args):
    budget = (4, args.iterations, 12, 8)
    native.initialize(args.library, args.policy, budget, True, schema=5)
    dll = native._library
    score = dll.cards_priority_material_score
    score.argtypes, score.restype = (c.c_void_p, c.c_int, native.DOUBLE), c.c_int
    predict = dll.cards_predict_neural_menu
    predict.argtypes = (c.c_void_p, c.c_void_p, c.c_int, c.POINTER(native.Knowledge), c.POINTER(native.PUBLIC_HISTORY),
                        c.POINTER(native._Action), c.c_size_t, c.c_int, native.DOUBLE, native.DOUBLE)
    predict.restype = c.c_int
    models = {"original": native._encoder}
    if args.refitted:
        models["refitted"] = native.load_model(dll, args.refitted)
    agents = (native._Agent * 2)(*[native._Agent(BOUNDED_PRIOR, 3, *budget, native._encoder) for _ in range(2)])
    rows, outcome_counts, unavailable = [], {}, {}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "positions.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for pair_index, colors in enumerate(native.PAIRINGS):
            matchup = "/".join(colors)
            for repeat in range(args.games_per_matchup):
                seed = args.seed + 10_000 * pair_index + repeat
                game = native.create_game(colors, seed, repeat % 2, False)
                report, samples, errors = native._Report(), [], []

                @native.HISTORY_OBSERVER
                def observe(_, position, knowledge, pointer, history, flags):
                    event = pointer.contents
                    if event.phase == PREGAME:
                        return 1
                    try:
                        value = c.c_double()
                        if not score(position, event.actor, c.byref(value)):
                            raise ValueError("Material evaluator rejected a live root")
                        values = {"material": value.value}
                        for name, model in models.items():
                            if not predict(model, position, event.actor, knowledge, history, None, 0, 30, None, c.byref(value)):
                                key = f"{name}/{event.phase}/{event.decision}"
                                unavailable[key] = unavailable.get(key, 0) + 1
                                return 1
                            values[name] = value.value
                        samples.append(dict(seed=seed, matchup=matchup, actor=event.actor, turn=event.turn, phase=event.phase,
                                            decision=event.decision, on_stack=bool(flags & 2), values=values))
                    except Exception as error:
                        errors.append(error)
                        return 0
                    return 1

                ok = native.play_training_match(game, agents, report, observe, limits=(50, 8000))
                if errors:
                    raise errors[0]
                if not ok or not 0 <= report.status <= 3:
                    raise RuntimeError(f"Calibration game failed for seed {seed}")
                status = native.MATCH_OUTCOMES[report.status]
                outcome_counts[status] = outcome_counts.get(status, 0) + 1
                for sample in samples:
                    terminal = (0 if report.status == 1 else (-1 if report.lost_players & (1 << sample["actor"]) else 1))
                    sample["terminal"] = terminal if report.status < 2 else None
                    stream.write(json.dumps(sample) + "\n")
                    if sample["terminal"] is not None:
                        rows.append(sample)
    if not rows:
        raise ValueError("No roots from completed calibration games")
    names = ("material", *models)
    stages = {"turns-1-10": [row for row in rows if row["turn"] <= 10],
              "turns-11-25": [row for row in rows if 11 <= row["turn"] <= 25],
              "turns-26+": [row for row in rows if row["turn"] > 25]}
    result = dict(seed=args.seed, budget=budget, library_sha256=native.digest(args.library),
                  original_sha256=native.digest(args.policy), refitted_sha256=native.digest(args.refitted) if args.refitted else None,
                  outcomes=outcome_counts, unavailable=unavailable, overall=summarize(rows, names),
                  by_stage={key: summarize(group, names) for key, group in stages.items() if group},
                  by_matchup={"/".join(pair): summarize(group, names) for pair in native.PAIRINGS
                              if (group := [row for row in rows if row["matchup"] == "/".join(pair)])})
    if args.refitted:
        dll.cards_pooled_model_destroy(models["refitted"])
    native.atomic_json(args.output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--refitted", type=Path)
    parser.add_argument("--seed", type=int, default=3480041400)
    parser.add_argument("--iterations", type=native.count_arg, default=64)
    parser.add_argument("--games-per-matchup", type=native.count_arg, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
