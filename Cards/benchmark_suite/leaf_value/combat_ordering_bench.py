"""Compare complete combat menus on fixed legal declarations."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from xmage_duel import ATTACK, ATTACKERS, BLOCK, BLOCKERS, LIBRARY, ZONE, NativeSearch, ProjectedDuel


def fixtures(search):
    robber = search.kind("Nest Robber")
    large = search.kind("Rumbling Baloth")
    small = search.kind("Sworn Guardian")
    forest = search.kind("Forest")
    board, library = ZONE["battlefield"], ZONE["library"]

    def attackers(life, count):
        duel = ProjectedDuel()
        duel.life[:] = (20, life)
        duel.phase, duel.turn, duel.decision = 6, 5, ATTACKERS
        # Without lethal combat damage, the attacker decks out before the next attack.
        rows = [(robber, 0, board, 0, 0, 0)] * count + [(forest, 1, library, 0, 0, 0)]
        return duel, rows, count, 2 ** count, lambda moves: 2 * sum(move.kind == ATTACK for move in moves) >= life

    duel = ProjectedDuel()
    duel.life[:] = (10, 20)
    duel.phase, duel.turn, duel.active, duel.decision = 8, 5, 1, BLOCKERS
    rows = ([(robber, 0, board, 0, 0, 0)] * 3 + [(large, 1, board, 1, 0, 1)] * 3
            + [(small, 1, board, 1, 0, 1)] * 9 + [(forest, 0, library, 0, 0, 0)])
    yield "small_attack", attackers(4, 3)
    yield "wide_attack", attackers(16, 9)
    yield "wide_block", (duel, rows, 3, 13 ** 3,
                         lambda moves: {move.target for move in moves if move.kind == BLOCK} == {3, 4, 5})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--choice-budget", type=int, default=0, help="override 128 fixed trajectories")
    args = parser.parse_args()
    if not 1 <= args.seeds <= 1000:
        parser.error("--seeds must be between 1 and 1000")
    if not 0 <= args.choice_budget <= 10_000_000:
        parser.error("--choice-budget must be between 0 and 10000000")
    variants = ("uct-uniform", "uct-combat-ranked", "uct-combat-ranked-80")
    iterations = 4096 if args.choice_budget else 128
    searches = [NativeSearch(args.library, None, False, name, 2, iterations, 16, track_choices=True,
                             choice_budget=args.choice_budget) for name in variants]
    output = {"seeds": args.seeds, "trajectory_cap": iterations, "choice_budget": args.choice_budget,
              "worlds": 2, "depth": 16, "fixtures": {}}
    try:
        for label, (duel, rows, size, combinations, hit) in fixtures(searches[0]):
            samples = {name: [] for name in variants}
            for seed in range(1, args.seeds + 1):
                for offset in range(len(variants)):
                    index = (seed + offset) % len(variants)
                    search = searches[index]
                    with search.position(duel, rows) as position:
                        started = perf_counter_ns()
                        plan = search.choose(position, seed, size)
                        elapsed = perf_counter_ns() - started
                    choices = search.work.tree_choices + search.work.forced_tree_choices + search.work.rollout_choices
                    trajectories = search.work.trajectories
                    if len(plan) != size or (choices < args.choice_budget if args.choice_budget else trajectories != iterations):
                        raise RuntimeError(f"Incomplete search for {label}, {variants[index]}, seed {seed}")
                    samples[variants[index]].append((hit(plan), elapsed / 1e6, choices, trajectories))
            output["fixtures"][label] = {"legal_declarations": combinations, **{
                name: {"hits": sum(ok for ok, _, _, _ in values),
                       "median_ms": median(ms for _, ms, _, _ in values),
                       "median_choices": median(n for _, _, n, _ in values),
                       "median_trajectories": median(n for _, _, _, n in values)}
                for name, values in samples.items()
            }}
    finally:
        for search in searches:
            search.close()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
