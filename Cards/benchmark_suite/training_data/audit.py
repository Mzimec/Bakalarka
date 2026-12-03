"""Audit the packed Deep Sets v2 examples and replay their original collection rules."""

import argparse
from collections import Counter, defaultdict
import ctypes as c
from hashlib import sha256
import json
from math import log
from pathlib import Path
from statistics import mean
import sys

import numpy as np


PHASES = {2: "upkeep", 3: "draw", 4: "main1", 5: "begin_combat", 6: "attackers", 8: "blockers",
          10: "first_damage", 11: "damage", 12: "end_combat", 13: "main2", 14: "end", 15: "cleanup"}
REQUESTS = {0: "priority", 6: "discard", 7: "scry", 11: "optional_effect", 12: "combat_damage",
            14: "trigger_order", 16: "trigger_target", 17: "combat"}
ACTIONS = {0: "cast_or_activate", 1: "mana", 2: "land", 3: "pass", 4: "concede", 9: "discard",
           10: "assign_damage", 11: "order_trigger", 12: "target_trigger", 13: "optional_effect", 15: "scry", 20: "combat"}
DECISIONS = ("priority", "attackers", "blockers", "combat_damage", "discard", "starter", "mulligan",
             "bottom", "trigger_order", "scry", "optional_effect", "trigger_target", "choose_move", "replacement",
             "replacement_order", "replacement_acceptance", "damage_order", "spell_target", "entry_copy", "entry_attachment")
NATIVE_ACTIONS = ("pass", "cast", "land", "skip_combat", "attack", "block", "assign_damage", "discard",
                  "choose_starter", "keep", "mulligan", "put_on_bottom", "tap_mana", "concede", "activate",
                  "order_trigger", "scry_keep", "scry_bottom", "scry_order", "accept_effect", "decline_effect",
                  "target_trigger", "sacrifice", "choose_replacement", "order_zone_move", "accept_replacement",
                  "decline_replacement", "order_player_damage", "order_damage_packet", "bind_spell_target",
                  "choose_entry_copy", "choose_entry_attachment")


def quantiles(values):
    return {f"p{quantile}": float(np.percentile(values, quantile)) for quantile in (10, 50, 90, 99)}


def audit_split(paths):
    hist = defaultdict(Counter)
    matchup_seeds = defaultdict(set)
    seats = defaultdict(dict)
    metrics = defaultdict(list)
    counts = Counter()
    for path in paths:
        matchup = path.stem.split("-", 1)[1].rsplit("-", 1)[0]
        with np.load(path, allow_pickle=False) as data:
            counts["reported_games"] += int(data["completed_games"])
            counts["skipped_limits"] += int(data["skipped_limits"])
            if not len(data["outcome"]):
                continue
            state, actions, visits = (data[key] for key in ("state", "actions", "visits"))
            if state.shape[1] != 42 or actions.shape[1] != 36:
                raise ValueError(f"Expected Deep Sets v2 features in {path}")
            action_index, offsets = data["actions_index"], data["actions_offsets"]
            arguments, argument_index = data["arguments"], data["arguments_index"]
            argument_offsets = data["arguments_offsets"]
            if "history" in data:
                counts["positions_with_public_history"] += int(np.any(data["history"] != 0, axis=(1, 2)).sum())
                counts["timing_pair_positions"] += int(np.count_nonzero(data["timing_pair"]))
            kinds = [ACTIONS[int(np.argmax(row[:21]))] for row in actions]
            phase_columns = state[:, 8:24].argmax(axis=1) + 1
            requests = state[:, 24:42].argmax(axis=1)
            turns = np.rint(np.expm1(state[:, 0])).astype(int)
            for i, (seed, seat, outcome) in enumerate(zip(data["seeds"], data["seats"], data["outcome"])):
                seed, seat, outcome = int(seed), int(seat), int(outcome)
                matchup_seeds[matchup].add(seed)
                seats[matchup, seed].setdefault(seat, Counter())[outcome] += 1
                phase = PHASES[int(phase_columns[i])]
                request = REQUESTS[int(requests[i])]
                low, high = map(int, offsets[i:i+2])
                votes = visits[low:high].tolist()
                total = sum(votes)
                n = len(votes)
                peak = max(votes)
                top = [j for j, v in enumerate(votes) if v == peak]
                action_kinds = kinds[low:high]

                counts["positions"] += 1
                hist["phase"][phase] += 1
                hist["request"][request] += 1
                hist["turn"][int(turns[i])] += 1
                hist["outcome"][outcome] += 1
                hist["matchup"][matchup] += 1
                hist["phase_request"][f"{phase}/{request}"] += 1
                if request == "priority" and "pass" in action_kinds:
                    hist["pass_offered_by_phase"][phase] += 1
                    if any(action_kinds[j] == "pass" for j in top):
                        hist["pass_among_top_by_phase"][phase] += 1
                    if not state[i, 1]:
                        counts["pass_offered_opponent_turn"] += 1
                if state[i, 4]:
                    hist["stack_nonempty_by_phase"][phase] += 1
                hist["menu_size"][n] += 1
                hist["visit_budget"][total] += 1
                counts["actor_active"] += bool(state[i, 1])
                counts["stack_nonempty"] += bool(state[i, 4])
                counts["unvisited_alternative"] += 0 in votes
                counts["top_vote_tie"] += len(top) > 1
                counts["top_share_ge_80pct"] += peak * 5 >= total * 4
                counts["pass_offered"] += "pass" in action_kinds
                counts["pass_among_top"] += any(action_kinds[j] == "pass" for j in top)
                counts["land_offered"] += "land" in action_kinds
                counts["land_among_top"] += any(action_kinds[j] == "land" for j in top)
                metrics["turn"].append(int(turns[i]))
                metrics["menu"].append(n)
                metrics["top_share"].append(peak / total)
                metrics["uniform_top1"].append(len(top) / n)
                for j, kind in enumerate(action_kinds):
                    hist["action_options"][kind] += 1
                    hist["visit_mass"][kind] += votes[j] / total
                for j in top:
                    hist["argmax_mass"][action_kinds[j]] += 1 / len(top)

                args = [[] for _ in votes]
                targets = [set() for _ in votes]
                arg_low, arg_high = map(int, argument_offsets[i:i+2])
                for row, index in zip(arguments[arg_low:arg_high], argument_index[arg_low:arg_high]):
                    owner, source, target, bundle = map(int, index)
                    args[owner].append((source, target, bundle, row.tobytes()))
                    if row[0] and target >= 0:
                        targets[owner].add(target)
                sources = defaultdict(set)
                signatures = defaultdict(list)
                for j, (row, index, bindings) in enumerate(zip(actions[low:high], action_index[low:high], args)):
                    source, bundle = map(int, index)
                    if action_kinds[j] == "cast_or_activate" and source >= 0 and targets[j]:
                        sources[source, bundle].add(tuple(sorted(targets[j])))
                    signatures[row.tobytes(), source, bundle, tuple(sorted(bindings))].append(votes[j])
                counts["different_targets_same_source"] += any(len(options) > 1 for options in sources.values())
                tied = [group for group in signatures.values() if len(group) > 1]
                counts["identical_encodings"] += bool(tied)
                counts["identical_encoding_different_visits"] += any(min(group) != max(group) for group in tied)
                counts["best_encoding_shared_with_worse"] += any(max(group) == peak > min(group) for group in tied)
                metrics["unavoidable_policy_kl"].append(sum(
                    v / total * log(v * len(group) / sum(group)) for group in tied for v in group if v))

    game_outcomes = defaultdict(Counter)
    for (matchup, _), game in seats.items():
        if game.keys() != {0, 1} or any(len(labels) != 1 for labels in game.values()):
            counts["games_missing_consistent_seats"] += 1
            continue
        first, second = (next(iter(game[seat])) for seat in (0, 1))
        if first != -second:
            raise ValueError(f"Inconsistent terminal labels in {matchup}")
        game_outcomes[matchup]["first_deck_win" if first == 1 else "second_deck_win" if first == -1 else "draw"] += 1
        hist["positions_per_game"][sum(sum(labels.values()) for labels in game.values())] += 1
    counts["represented_games"] = len(seats)
    if not counts["positions"]:
        raise ValueError("Cannot summarize a split with no positions")
    return dict(counts=counts, distributions=hist, game_outcomes=game_outcomes,
                quantiles={key: quantiles(metrics[key]) for key in ("turn", "menu", "top_share")},
                means={key: mean(values) for key, values in metrics.items()}), matchup_seeds


def replay(data, teacher, manifest, seeds_by_matchup, games_per_matchup, teacher_model, compare_encoder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import train_native as native

    if native.digest(teacher) != manifest["native"]:
        raise ValueError("Replay must use the exact DLL that generated these examples")
    extended = manifest.get("format") == 3
    if manifest.get("teacher_sha256") != (native.digest(teacher_model) if teacher_model else None):
        raise ValueError("Replay must use the recorded teacher checkpoint")
    scaffold = data / ("encoder-history.pv" if extended else "encoder-v2.pv")
    native.initialize(teacher.resolve(), scaffold, tuple(manifest["budget"]), extended,
                      manifest.get("teacher", "heuristic"), teacher_model.resolve() if teacher_model else None)
    comparison = None
    if compare_encoder:
        comparison = native._library.cards_pooled_model_load(str(compare_encoder.resolve()).encode("utf-8"))
        if not comparison:
            raise ValueError(f"Unable to load comparison encoder {compare_encoder}")
    backend, selection, model = native._teacher
    args = (native._Agent * 2)(*(native._Agent(backend, selection, *native._budget, model) for _ in range(2)))
    counters = defaultdict(Counter)
    unsupported_actions = Counter()
    failures = []

    @native.FEATURE_VISITOR
    def ignore_features(*_):
        pass

    def supported(encoder, position, knowledge, actions):
        return native._library.cards_visit_entity_features(encoder, position, knowledge, actions,
                                                          len(actions), ignore_features, None)

    @native.TRAINING_OBSERVER
    def observe(_, position, knowledge, pointer):
        event = pointer.contents
        count = event.root_statistics_count
        kind = DECISIONS[event.decision]
        row = counters[kind]
        row["reported"] += 1
        if not 2 <= count <= 64:
            row["menu_filter"] += 1
        elif event.covered_actions < 2:
            row["coverage_filter"] += 1
        else:
            actions = (native._Action * count)(*(r.action for r in event.root_statistics[:count]))
            try:
                encoded = supported(native._encoder, position, knowledge, actions)
                if comparison:
                    reference = supported(comparison, position, knowledge, actions)
                    row["comparison_both" if encoded and reference else "comparison_current_only" if encoded
                        else "comparison_other_only" if reference else "comparison_neither"] += 1
                if encoded:
                    row["encodable"] += 1
                else:
                    row["encoder_reject"] += 1
                    if not supported(native._encoder, position, knowledge, (native._Action * 0)()):
                        row["board_reject"] += 1
                    else:
                        row["menu_reject"] += 1
                        for action in actions:
                            if not supported(native._encoder, position, knowledge, (native._Action * 1)(action)):
                                unsupported_actions[NATIVE_ACTIONS[action.kind]] += 1
            except Exception as error:
                failures.append(error)
                return 0
        return 1

    total = 0
    for colors in native.PAIRINGS:
        seeds = sorted(seeds_by_matchup.get("-".join(colors), ()))
        selected = min(games_per_matchup, len(seeds))
        for i in range(selected):
            seed = seeds[len(seeds) * i // selected]
            game = native.create_game(colors, seed, seed % 2)
            report = native._Report()
            ok = native._library.cards_play_training_match(c.byref(game), args, 100, 8000, c.byref(report), observe, None)
            if failures:
                raise RuntimeError(f"Observation failed on seed {seed}") from failures[0]
            if not ok or report.status not in (0, 1):
                raise RuntimeError(f"Archived seed {seed} no longer ends in a result")
            total += 1
        print(f"Replay {'/'.join(colors)}: {selected} games", flush=True)
    if comparison:
        native._library.cards_pooled_model_destroy(comparison)
    return dict(games=total, by_decision=counters, totals=sum(counters.values(), Counter()),
                unsupported_actions=unsupported_actions,
                comparison_sha256=native.digest(compare_encoder) if compare_encoder else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="original teacher DLL for collection-gate replay")
    parser.add_argument("--teacher-model", type=Path, help="recorded model if the teacher was neural PUCT")
    parser.add_argument("--compare-encoder", type=Path, help="compare encoder support on the same replay roots")
    parser.add_argument("--replay-per-matchup", type=int, default=10)
    args = parser.parse_args()
    if args.replay_per_matchup < 1:
        parser.error("--replay-per-matchup must be positive")
    if args.compare_encoder and not args.teacher:
        parser.error("--compare-encoder requires --teacher for replay")
    manifest_path = args.data / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema"] != 2:
        raise ValueError("This audit expects schema 2")
    splits = {}
    seeds = {}
    for split in ("train", "validation"):
        paths = sorted(args.data.glob(f"{split}-*.npz"))
        if not paths:
            raise ValueError(f"Missing {split} shards")
        splits[split], seeds[split] = audit_split(paths)
        print(f"{split}: {splits[split]['counts']['positions']} examples", flush=True)
    train_seeds, validation_seeds = (set.union(*seeds[split].values()) for split in ("train", "validation"))
    result = dict(manifest=manifest, manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                  shared_seeds=len(train_seeds & validation_seeds), splits=splits)
    if args.teacher:
        result["replay"] = replay(args.data, args.teacher, manifest, seeds["train"], args.replay_per_matchup,
                                  args.teacher_model, args.compare_encoder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
