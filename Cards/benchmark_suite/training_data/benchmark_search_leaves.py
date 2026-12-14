"""Measure value scales on nonterminal states actually evaluated inside bounded search."""

import argparse
import ctypes as c
import json
from pathlib import Path

from learning_curve import native
from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE


class Leaf(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("turn", "phase", "decision", "viewer")] + [
        ("material", c.c_double), ("neural", c.c_double)]


Observer = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(Leaf))


def describe(np, values):
    data = np.asarray(values, dtype=float)
    if not len(data):
        return None
    material, neural = data.T
    return dict(leaves=len(data), material_std=float(material.std()), neural_std=float(neural.std()),
                material_saturated=float(np.mean(np.abs(material) >= .99)),
                neural_saturated=float(np.mean(np.abs(neural) >= .99)),
                mean_absolute_gap=float(np.mean(np.abs(material - neural))),
                correlation=float(np.corrcoef(material, neural)[0, 1]) if material.std() and neural.std() else None)


def run(args):
    budget = (4, args.iterations, 12, 8)
    native.initialize(args.library, args.model, budget, True, schema=5)
    play = native._library.cards_play_candidate_leaf_probe
    play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                     c.POINTER(native._Report), c.POINTER(native.CandidateSearchOptions), Observer, c.c_void_p)
    play.restype = c.c_int
    agents = (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, native._encoder) for _ in range(2)])
    options = (native.CandidateSearchOptions * 2)(*[native.CandidateSearchOptions(0, 0, 1) for _ in range(2)])
    args.output.mkdir(parents=True, exist_ok=False)
    groups = {"all": [], "turns-1-10": [], "turns-11-25": [], "turns-26+": []}
    games = []
    with (args.output / "leaves.jsonl").open("x", encoding="utf-8") as stream:
        for index, matchup in enumerate(native.PAIRINGS):
            seed = args.seed + index * 10_000
            game = native.create_game(matchup, seed, index % 2, False)
            observed = []

            @Observer
            def observe(_, pointer):
                leaf = pointer.contents
                observed.append((leaf.turn, leaf.phase, leaf.decision, leaf.viewer, leaf.material, leaf.neural))

            report = native._Report()
            if not play(c.byref(game), agents, 50, 8000, c.byref(report), options, observe, None) or report.status not in range(4):
                raise RuntimeError(f"Leaf probe failed on {matchup}, seed {seed}")
            for turn, phase, decision, viewer, material, neural in observed:
                band = "turns-1-10" if turn <= 10 else "turns-11-25" if turn <= 25 else "turns-26+"
                groups[band].append((material, neural))
                groups["all"].append((material, neural))
                stream.write(json.dumps(dict(seed=seed, turn=turn, phase=phase, decision=decision, viewer=viewer,
                                             material=material, neural=neural)) + "\n")
            games.append(dict(matchup="/".join(matchup), seed=seed, leaves=len(observed), status=native.MATCH_OUTCOMES[report.status]))
    native.atomic_json(args.output / "summary.json", dict(budget=budget, library_sha256=native.digest(args.library),
                       model_sha256=native.digest(args.model), games=games,
                       scores={name: describe(native.np, group) for name, group in groups.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3480051400)
    parser.add_argument("--iterations", type=native.count_arg, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
