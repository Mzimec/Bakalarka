"""Compare direct policies and native inference cost on rule-verified stack variants."""

import argparse
from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from fit_tactical_positions import encode
from tactical_training_data import bind, menu, native, position, read_fixtures


def compare(library, archive, models, repeats, rounds):
    library = library.resolve(strict=True)
    native.initialize(library, None, (4, 24, 12, 8), extended=True)
    dll = bind(library)
    fixtures = read_fixtures(archive)
    semantics = native.semantic_bundles(dll)
    results = {}
    with ExitStack() as cleanup:
        cases = []
        for fixture in fixtures.values():
            state = cleanup.enter_context(position(dll, fixture))
            actions = menu(dll, state)
            array = (native._Action * len(actions))(*(native._Action(*action) for action in actions))
            scores = (c.c_double * len(actions))()
            value = c.c_double()
            cases.append((fixture, state, actions, array, scores, value, dll.cards_priority_actor(state)))
        lanes = {}
        for directory in models:
            path = directory / "agent.pv"
            handle = native.load_model(dll, path.resolve(strict=True), (5,))
            cleanup.callback(dll.cards_pooled_model_destroy, handle)
            model = native.load_training_model(directory / "step-05000.npz")
            rows, latencies, activations = [], [], []
            lanes[directory.name] = (handle, latencies)
            results[directory.name] = dict(stack_context=model.stack_context, model_sha256=native.digest(path),
                                           positions=rows, inference=latencies, activations=activations)
            for case in cases:
                fixture, state, actions, _, scores, value, _ = case
                features = encode(handle, state, fixture, actions, semantics)
                projected = model._forward([features])
                predict(dll, handle, case)
                native.np.testing.assert_allclose(scores, projected["logits"], atol=1e-10)
                native.np.testing.assert_allclose(value.value, projected["values"][0], atol=1e-10)
                right = actions.index(fixture.expected)
                wrong, = (i for i, action in enumerate(actions) if action[0] == fixture.expected[0] and i != right)
                rows.append(dict(name=fixture.name, top1=max(range(len(scores)), key=scores.__getitem__) == right,
                                 margin=scores[right] - scores[wrong], actions=len(actions)))
                activations.append(latent_metrics(model, fixture.name, projected))
        calls = rounds * len(cases)
        order = list(lanes.values())
        for repeat in range(repeats):
            for handle, latencies in order[::(-1 if repeat % 2 else 1)]:
                start_cpu = process_time_ns()
                start_wall = perf_counter_ns()
                for _ in range(rounds):
                    for case in cases:
                        predict(dll, handle, case)
                latencies.append(dict(wall_us=(perf_counter_ns() - start_wall) / (1000 * calls),
                                      cpu_us=(process_time_ns() - start_cpu) / (1000 * calls)))
        for result in results.values():
            if result["inference"]:
                result["median_us"] = {key: median(sample[key] for sample in result["inference"])
                                       for key in ("wall_us", "cpu_us")}
    return dict(library_sha256=native.digest(library), fixtures_sha256=native.digest(archive),
                calls_per_repeat=calls if repeats else 0, models=results)


def latent_metrics(model, name, projected):
    np = native.np
    result = dict(name=name)
    for label, inputs, latent, projection, bias in (
        ("state", "Xs", "hs", "ws", "bs"), ("action", "Xa", "ha", "wa", "ba"),
    ):
        preactivation = projected[inputs] @ model.weights[projection] + model.weights[bias]
        result[label] = dict(absolute_p95=float(np.percentile(np.abs(preactivation), 95)),
                             saturated_fraction=float(np.mean(np.abs(projected[latent]) >= .99)))
    if "context_messages" in projected:
        messages, spells, scales = (projected[key] for key in ("context_messages", "context_spells", "context_scales"))
        context = np.zeros_like(projected["he"])
        np.add.at(context, spells, projected["hr"][messages] * scales[:, None])
        context = context[np.unique(spells)]
        result["entity_context"] = dict(mean_norm=float(np.linalg.norm(context, axis=1).mean()),
                                        variance=float(context.var(axis=0).mean()))
    return result


def predict(dll, model, case):
    fixture, state, actions, array, scores, value, actor = case
    if not dll.cards_predict_neural_menu(model, state, actor, c.byref(fixture.knowledge),
                                         None, array, len(actions), 30, scores, c.byref(value)):
        raise RuntimeError(f"Native prediction failed: {fixture.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--model", type=Path, nargs="+", required=True, help="directories from fit_tactical_positions.py")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rounds", type=native.count_arg, default=2000)
    args = parser.parse_args()
    if args.repeats < 0 or len({path.name for path in args.model}) != len(args.model):
        parser.error("Use a nonnegative repeat count and distinct model directory names")
    print(json.dumps(compare(args.library, args.fixtures, args.model, args.repeats, args.rounds), indent=2))
