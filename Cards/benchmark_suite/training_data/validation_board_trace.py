"""Replay a validation seed and log visible board growth, choices and search work."""

import argparse
from collections import Counter
import ctypes as c
import json
from pathlib import Path
from time import process_time

from validation_cost import native
from native.checks.differential import PositionImage, TriggerFacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--library", type=Path, help="optional instrumented build of the pinned engine")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--turns", type=native.count_arg, default=28)
    parser.add_argument("--cpu-seconds", type=native.count_arg, default=300,
                        help="stop at the first observed decision after this duration")
    args = parser.parse_args()
    root = args.run.resolve()
    config = json.loads((root / "generation-001/data/dataset.json").read_text(encoding="utf-8"))
    run = json.loads((root / "state.json").read_text(encoding="utf-8"))
    pinned = Path(run["options"]["library"])
    teacher = Path(run["options"]["initial"]["model"])
    if native.digest(pinned) != config["native"] or native.digest(teacher) != config["teacher_sha256"]:
        raise ValueError("The engine or initial model differs from the collection")
    library = (args.library or pinned).resolve()
    native.initialize(library, root / "generation-001/data/encoder-v4.pv", tuple(config["budget"]),
                      True, config["teacher"], teacher, config["schema"])
    dll = native._library
    dll.cards_priority_image.argtypes = (c.c_void_p, c.POINTER(PositionImage))
    dll.cards_priority_image.restype = None
    dll.cards_priority_permanent_facts.argtypes = (c.c_void_p, c.c_int32, c.POINTER(TriggerFacts))
    dll.cards_priority_permanent_facts.restype = c.c_bool
    predict = dll.cards_native_predict_with_history
    predict.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(native.Knowledge), c.POINTER(native.PUBLIC_HISTORY),
                        c.POINTER(native._Action), c.c_size_t, native.DOUBLE, native.DOUBLE)
    predict.restype = c.c_int
    names = {}
    for color in ("white", "red"):
        for name, _ in native.load_arena_starter(color).cards:
            encoded = name.encode("utf-8")
            names[dll.cards_definition_id(encoded, len(encoded))] = name
    for name in ("Cat", "Goblin", "Spirit"):
        encoded = name.encode("utf-8")
        kind = dll.cards_definition_id(encoded, len(encoded))
        if kind:
            names[kind] = name

    game = native.create_game(("white", "red"), args.seed, args.seed % 2, config["open_lists"])
    report = native._Report()
    image = PositionImage()
    facts = TriggerFacts()
    errors = []
    started = process_time()
    last = started
    previous_turn = -1
    cpu_limited = False
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", encoding="utf-8", buffering=1) as stream:
        def write(row):
            stream.write(json.dumps(row) + "\n")

        write(dict(seed=args.seed, budget=config["budget"], library_sha256=native.digest(library),
                   model_sha256=config["teacher_sha256"], turn_limit=args.turns, cpu_limit=args.cpu_seconds))

        @native.HISTORY_OBSERVER
        def observe(_, position, knowledge, pointer, history, _flags):
            nonlocal last, previous_turn, cpu_limited
            now = process_time()
            event = pointer.contents
            try:
                dll.cards_priority_image(position, c.byref(image))
                if image.turn != event.turn or image.phase != event.phase or not 0 <= image.card_count <= 256:
                    raise ValueError("The native position image does not match the decision")
                field, zones = [], Counter()
                for slot in range(image.card_count):
                    card = image.cards[slot]
                    zones[card.owner, card.zone] += 1
                    if card.zone != 3:
                        continue
                    if not dll.cards_priority_permanent_facts(position, slot, c.byref(facts)):
                        raise ValueError(f"Cannot read battlefield card {slot}")
                    field.append(dict(slot=slot, card=names.get(facts.kind, str(facts.kind)),
                                      controller=card.owner ^ card.control_changed, types=facts.types,
                                      power=facts.power, toughness=facts.toughness, keywords=facts.keywords,
                                      tapped=card.tapped, combat=card.combat_flags,
                                      blocking=card.blocking_card))
                fields = ("turn", "phase", "decision", "actor", "options", "trajectories", "advances",
                          "neural_priors", "neural_values", "history_advances")
                combat_root = []
                if event.decision == 1 and event.root_statistics_count == 2:
                    roots = event.root_statistics[:2]
                    options = (native._Action * 2)(*(root.action for root in roots))
                    logits, value = (c.c_double * 2)(), c.c_double()
                    supported = predict(native._teacher[2], position, knowledge, history, options, 2,
                                        logits, c.byref(value))
                    combat_root = [dict(kind=option.action.kind, slot=option.action.card, visits=option.visits,
                                        mean_value=option.mean_value, logit=logits[i] if supported else None)
                                   for i, option in enumerate(roots)]
                write(dict(**{name: getattr(event, name) for name in fields}, life=list(image.life),
                           active=image.active, battlefield=field, stack=image.stack_size,
                           zones={f"{owner}/{zone}": count for (owner, zone), count in zones.items()},
                           action=[getattr(event.action, name) for name, _ in native._Action._fields_],
                           combat_root=combat_root,
                           cpu_since_previous_observer=now - last, cpu_seconds=now - started))
                if event.turn != previous_turn:
                    previous_turn = event.turn
                    print(f"Seed {args.seed}, turn {event.turn}, life {list(image.life)}, "
                          f"{len(field)} permanents, {now - started:.1f} CPU s", flush=True)
            except Exception as error:
                errors.append(error)
                return 0
            cpu_limited = now - started >= args.cpu_seconds
            last = process_time()
            return not cpu_limited

        ok = native.play_training_match(game, native.match_agents("teacher", 0), report, observe,
                                        limits=(args.turns, native.COLLECTION_LIMITS[1]))
        if errors:
            raise errors[0]
        if not ok or report.status not in range(5) or (report.status == 4 and not cpu_limited):
            raise RuntimeError(f"Native match failed with status {report.status}")
        result = dict(status="cpu_limit" if cpu_limited else native.MATCH_OUTCOMES[report.status], turn=report.turn,
                      cpu_seconds=process_time() - started, lost_players=report.lost_players,
                      searches=sum(report.searches), trajectories=sum(report.trajectories), advances=sum(report.advances))
        write(result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
