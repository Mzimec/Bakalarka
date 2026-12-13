"""Compare transition predictions against simulator labels on the stalled Serra Angel roots."""

import argparse
import ctypes as c
import json
from pathlib import Path

from validation_cost import native
from native.checks.differential import TriggerFacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True, help="archived run containing the initial self-play model")
    parser.add_argument("--data", type=Path, required=True, help="dataset used by the transition checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    current = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    if native.digest(args.library) != current["native"]:
        raise ValueError("This library differs from the native encoder used to train the checkpoint")
    origin = json.loads((args.replay / "generation-001/data/dataset.json").read_text(encoding="utf-8"))
    run = json.loads((args.replay / "state.json").read_text(encoding="utf-8"))
    teacher = Path(run["options"]["initial"]["model"])
    if native.digest(teacher) != origin["teacher_sha256"]:
        raise ValueError("The archived self-play model differs from its manifest")
    native.initialize(args.library.resolve(), args.data / "encoder-v4.pv", tuple(origin["budget"]),
                      True, origin["teacher"], teacher, origin["schema"])
    dll = native._library
    dll.cards_priority_permanent_facts.argtypes = (c.c_void_p, c.c_int32, c.POINTER(TriggerFacts))
    dll.cards_priority_permanent_facts.restype = c.c_bool
    semantics = native.semantic_bundles(dll)
    base = native.PolicyValueModel.load(args.checkpoint)
    model = native.TransitionPolicyValueModel(transition_weight=0, hidden=base.hidden, seed=71,
                                             relation_pooling=native.checkpoint_pooling(args.checkpoint),
                                             mean_entity_groups=native.checkpoint_mean_entity_groups(args.checkpoint))
    if not model.resume(base, args.checkpoint):
        raise ValueError("The checkpoint does not contain a trained transition head")
    serra = dll.cards_definition_id(b"Serra Angel", len(b"Serra Angel"))
    seed = 95250002
    rows, errors = [], []

    @native.HISTORY_OBSERVER
    def observe(_, position, knowledge, pointer, history, _flags):
        event = pointer.contents
        if event.actor or event.decision != 1 or event.turn not in (23, 27) or event.root_statistics_count != 2:
            return 1
        try:
            roots = event.root_statistics[:2]
            actions = (native._Action * 2)(*(root.action for root in roots))
            facts = TriggerFacts()
            if not dll.cards_priority_permanent_facts(position, actions[0].card, c.byref(facts)) or facts.kind != serra:
                return 1
            labels = native.CombatTransitions()
            config = native.Config(seed ^ event.turn, 16, 0, 0, knowledge.contents)
            if not dll.cards_priority_combat_transitions(position, c.byref(config), actions, c.byref(labels)) or not labels.matched_worlds:
                raise ValueError("No complete transition labels for the Serra Angel root")
            raw = native.encode_root(position, knowledge, actions, history=history, extended=True)
            if raw is None:
                raise ValueError("The training encoder could not encode the Serra Angel root")
            arrays = {}
            for name in native.ROW_INDEXES:
                values, indices = raw[name]
                arrays[name] = tuple(map(tuple, values.tolist())), indices.tolist()
            item = native.unpack_features(raw["state"].tolist(), arrays, semantics, True)
            predictions = model.predict_transitions([item])
            rows.append(dict(turn=event.turn, matched_worlds=labels.matched_worlds,
                             moves=[dict(action={3: "skip", 4: "attack"}[action.kind], visits=root.visits,
                                         simulator=dict(zip(native.TRANSITION_FIELDS, labels.mean[i])),
                                         predicted=dict(zip(native.TRANSITION_FIELDS, predictions[i].tolist())))
                                    for i, (action, root) in enumerate(zip(actions, roots))]))
        except Exception as error:
            errors.append(error)
            return 0
        return 1

    game = native.create_game(("white", "red"), seed, 0, origin["open_lists"])
    report = native._Report()
    ok = native.play_training_match(game, native.match_agents("teacher", 0), report, observe, limits=(27, 8000))
    if errors:
        raise errors[0]
    if not ok or report.status not in range(4) or {row["turn"] for row in rows} != {23, 27}:
        raise RuntimeError("The replay did not reach both Serra Angel roots")
    result = dict(seed=seed, checkpoint_sha256=native.digest(args.checkpoint), roots=rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
