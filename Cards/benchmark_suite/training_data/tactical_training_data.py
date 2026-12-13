"""Export rule-engine fixtures with independent policy and successor reference labels."""

import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes as c
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from struct import unpack
import subprocess

from compare_bounded_positions import PositionImage, Result, RootRow, bind_replay, native


np = native.np
MATERIAL_BACKEND = 0
HOLDOUT = frozenset({
    "bluff/hold-glint-hidden-land", "end-step/hold-opt-hidden-bite",
    "phases/guardian-before-combat", "phases/spend-held-mana-on-trick-when-blocked",
    "next-turn/remove-dragon-before-attack", "combat/remove-blocker-before-declaration",
    "removal/kill-lord-instead-of-attacker", "mana/counter-lethal-shock",
})


def action_key(action):
    return tuple(getattr(action, name) for name, _ in action._fields_)


@dataclass(frozen=True)
class Fixture:
    name: str
    image: PositionImage
    knowledge: native.Knowledge
    expected: tuple[int, ...]


def read_fixtures(path):
    def read_exact(stream, length):
        data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"Incomplete fixture archive {path}")
        return data

    classes = (PositionImage, native.Knowledge, native._Action)
    with path.open("rb") as stream:
        magic, *widths, count = unpack("<8sIIII", read_exact(stream, 24))
        if magic != b"CARDFIX1" or widths != list(map(c.sizeof, classes)) or not 1 <= count <= 1000:
            raise ValueError(f"Incompatible fixture ABI in {path}")
        rows = {}
        for _ in range(count):
            length, = unpack("<I", read_exact(stream, 4))
            if not 1 <= length <= 256:
                raise ValueError(f"Invalid name length in {path}")
            name = read_exact(stream, length).decode("ascii")
            image, knowledge, expected = (cls.from_buffer_copy(read_exact(stream, width))
                                          for cls, width in zip(classes, widths))
            if name in rows:
                raise ValueError(f"Duplicate fixture {name}")
            rows[name] = Fixture(name, image, knowledge, action_key(expected))
        if stream.read(1):
            raise ValueError(f"Trailing data in {path}")
    return rows


def bind(library):
    dll = bind_replay(library)
    pointer = c.c_void_p
    dll.cards_priority_create.argtypes, dll.cards_priority_create.restype = (c.POINTER(PositionImage),), pointer
    dll.cards_predict_neural_menu.argtypes = (pointer, pointer, c.c_int, c.POINTER(native.Knowledge),
        c.POINTER(native.PUBLIC_HISTORY), c.POINTER(native._Action), c.c_size_t, c.c_int, native.DOUBLE, native.DOUBLE)
    dll.cards_predict_neural_menu.restype = c.c_int
    dll.cards_modular_create.argtypes, dll.cards_modular_create.restype = (), pointer
    dll.cards_modular_destroy.argtypes, dll.cards_modular_destroy.restype = (pointer,), None
    dll.cards_modular_choose.argtypes, dll.cards_modular_choose.restype = (pointer, pointer, c.POINTER(native._Action)), c.c_int
    return dll


@contextmanager
def position(dll, fixture):
    handle = dll.cards_priority_create(c.byref(fixture.image))
    if not handle:
        raise ValueError(f"Engine rejected position {fixture.name}")
    try:
        yield handle
    finally:
        dll.cards_priority_destroy(handle)


def menu(dll, handle):
    count = dll.cards_priority_actions(handle, None, 0)
    actions = (native._Action * count)()
    if dll.cards_priority_actions(handle, actions, count) != count:
        raise RuntimeError("The legal menu changed during capture")
    return tuple(action_key(action) for action in actions)


def successor(dll, fixture, action):
    """Apply one legal action and produce the actual successor and updated evidence."""
    after = PositionImage()
    evidence = native.Knowledge.from_buffer_copy(fixture.knowledge)
    with position(dll, fixture) as copy:
        if not dll.cards_priority_apply_with_history(copy, native._Action(*action), None, c.byref(evidence),
                                                     c.byref(fixture.image), c.byref(after)):
            raise ValueError(f"Cannot apply {action} in {fixture.name}")
        actor = dll.cards_priority_actor(copy)
    return Fixture(fixture.name, after, evidence, ()), actor


def reference_search(dll, handle, evidence, seed, iterations, worlds, depth, width=0):
    config = native.Config(seed, worlds, iterations, depth, evidence, 0, 8)
    rows = (RootRow * width)() if width else None
    result, count = Result(), c.c_size_t()
    before = dll.cards_priority_hash(handle)
    if not dll.cards_priority_search_report(handle, c.byref(config), MATERIAL_BACKEND, c.byref(result),
                                            rows, width, c.byref(count)):
        raise RuntimeError("Material reference search failed")
    if result.search.trajectories != iterations or dll.cards_priority_hash(handle) != before:
        raise RuntimeError("Reference budget or position restoration failed")
    if rows is not None and count.value > width:
        raise RuntimeError("Reference menu exceeded the result buffer")
    return dict(seed=seed, worlds=result.worlds, value=result.mean_value, advances=result.search.advances,
                choice=action_key(result.search.choice),
                actions=[dict(action=action_key(row.action), visits=row.visits,
                              q=row.mean_value if row.visits else None) for row in rows[:count.value]] if rows is not None else [])


def summarize_policy(actions, expected, references):
    indexes = {action: index for index, action in enumerate(actions)}
    by_action = [{row["action"]: row for row in ref["actions"]} for ref in references]
    votes = Counter(ref["choice"] for ref in references)
    sizes = [sum(row["visits"] for row in ref.values()) for ref in by_action]
    proposed = np.zeros(len(actions))
    for ref, size in zip(by_action, sizes):
        if not size or not set(ref).issubset(indexes):
            raise ValueError("Reference did not report visits on its legal menu")
        for action, row in ref.items():
            proposed[indexes[action]] += row["visits"] / size
    proposed /= len(references)
    winner, votes_for_winner = votes.most_common(1)[0]
    minimum_agreement = (4 * len(references) + 4) // 5
    supported = [expected]
    for action in actions:
        if action == expected or any(action not in ref or expected not in ref for ref in by_action):
            continue
        rows = [(ref[action], ref[expected]) for ref in by_action]
        if all(a["visits"] >= 8 and e["visits"] >= 8 for a, e in rows):
            if all(abs(a["q"] - e["q"]) <= .025 for a, e in rows):
                supported.append(action)
    reliable = votes_for_winner >= minimum_agreement and winner in supported
    # Use the scripted action and only equivalences independently supported across seeds.
    target = np.zeros(len(actions))
    for action in supported:
        target[indexes[action]] = 1 / len(supported)
    return dict(acceptable=supported, reliable=reliable, agreement=votes_for_winner / len(references),
                consensus=winner, scripted_votes=votes[expected], policy=target.tolist(), visit_policy=proposed.tolist())


def label_successor(dll, fixture, actor, action, args):
    after, next_actor = successor(dll, fixture, action)
    lost = after.image.lost_players
    if after.image.closed or lost:
        target = 0. if lost in (0, 3) else -1. if lost & (1 << actor) else 1.
        return dict(action=action, terminal=True, next_actor=next_actor, value=target, reliable=True, reference=[])
    with position(dll, after) as child:
        try:
            samples = [reference_search(dll, child, after.knowledge, seed ^ 0x9E3779B9, args.successor_iterations,
                                        args.worlds, args.depth) for seed in args.seeds]
        except RuntimeError as error:
            return dict(action=action, terminal=False, next_actor=next_actor, value=None, reliable=False, error=str(error))
    outcomes = [(1 if next_actor == actor else -1) * row["value"] for row in samples]
    return dict(action=action, terminal=False, next_actor=next_actor,
                value=mean(outcomes), reliable=max(outcomes) - min(outcomes) <= .25, reference=outcomes)


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "fixtures.bin"
    if not source.exists():
        temporary = source.with_suffix(".tmp")
        subprocess.run([str(args.tactical.resolve(strict=True)), "--export-fixtures", str(temporary.resolve())], check=True)
        temporary.replace(source)
    fixtures = read_fixtures(source)
    dll = bind(args.library.resolve(strict=True))
    report_path = args.output / "reference.json"
    provenance = dict(library=native.digest(args.library), fixture_archive=native.digest(source),
                      worlds=args.worlds, depth=args.depth, iterations=args.iterations,
                      successor_iterations=args.successor_iterations, seeds=args.seeds, stronger_iterations=args.stronger_iterations)
    report = dict(settings=provenance, fixtures={})
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["settings"] != provenance:
            raise ValueError("Choose a new output directory for different reference settings")
    for name, fixture in fixtures.items():
        if name in report["fixtures"]:
            continue
        with position(dll, fixture) as handle:
            actions = menu(dll, handle)
            actor = dll.cards_priority_actor(handle)
            if fixture.expected not in actions:
                raise ValueError(f"Scripted action is missing from {name}")
            refs = [reference_search(dll, handle, fixture.knowledge, seed, args.iterations, args.worlds,
                                     args.depth, len(actions)) for seed in args.seeds]
            policy = summarize_policy(actions, fixture.expected, refs)
            if not policy["reliable"] and args.stronger_iterations > args.iterations:
                stronger = [reference_search(dll, handle, fixture.knowledge, seed, args.stronger_iterations,
                                             args.worlds, args.depth, len(actions)) for seed in args.seeds]
                policy = summarize_policy(actions, fixture.expected, stronger)
            else:
                stronger = []
            # Keep both the scripted continuation and the strongest distinct challenger.
            challenge = max((i for i, action in enumerate(actions) if action != fixture.expected),
                            key=policy["visit_policy"].__getitem__)
            branch_actions = [fixture.expected, actions[challenge]]
            if len(actions) > 2 and policy["consensus"] not in branch_actions:
                branch_actions.append(policy["consensus"])
            continuations = [label_successor(dll, fixture, actor, act, args) for act in branch_actions]
        report["fixtures"][name] = dict(category=name.split("/", 1)[0], actor=actor, actions=actions,
                                      expected=fixture.expected, split="holdout" if name in HOLDOUT else "train",
                                      reference=refs, stronger_reference=stronger, successors=continuations, **policy)
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(report_path)
        print(f"{name} ({'holdout' if name in HOLDOUT else 'train'}) agreement {policy['agreement']:.0%}, "
              f"{'accepted' if policy['reliable'] else 'unresolved'}, {len(actions)} actions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "tactical", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--iterations", type=native.count_arg, default=1024)
    parser.add_argument("--stronger-iterations", type=native.count_arg, default=4096)
    parser.add_argument("--successor-iterations", type=native.count_arg, default=512)
    parser.add_argument("--worlds", type=native.count_arg, default=8)
    parser.add_argument("--depth", type=native.count_arg, default=24)
    parser.add_argument("--seeds", type=native.count_arg, nargs="+", default=[7, 31, 101, 260, 2026])
    args = parser.parse_args()
    if (len(args.seeds) != len(set(args.seeds)) or max(args.seeds) >= 2**32 or args.depth > 128
            or args.worlds > min(64, args.iterations, args.successor_iterations)):
        parser.error("Use distinct seeds and a reference budget covering the sampled worlds")
    collect(args)
