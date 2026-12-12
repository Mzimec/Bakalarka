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


def audit_split(paths, opponents=()):
    hist = defaultdict(Counter)
    matchup_seeds = defaultdict(set)
    seats = defaultdict(dict)
    mixed_teacher_seats = {}
    metrics = defaultdict(list)
    counts = Counter()
    for path in paths:
        matchup = path.stem.split("-", 1)[1].rsplit("-", 1)[0]
        with np.load(path, allow_pickle=False) as data:
            counts["reported_games"] += int(data["completed_games"])
            counts["skipped_limits"] += int(data["skipped_limits"])
            if opponents:
                matchups = {int(seed): (int(opponent), int(teacher), int(starter))
                            for seed, opponent, teacher, starter in data["game_matchups"]}
                if len(matchups) != int(data["completed_games"]):
                    raise ValueError(f"Missing or duplicate game assignments in {path}")
                for opponent, teacher, starter in matchups.values():
                    if opponent >= len(opponents) or teacher > 1 or starter > 1:
                        raise ValueError(f"Invalid game assignment in {path}")
                    hist["games_by_opponent"][opponents[opponent][0]] += 1
                mixed_teacher_seats.update({(matchup, seed): teacher for seed, (opponent, teacher, _) in matchups.items()
                                            if opponents[opponent][0] != "teacher"})
                for seed, seat in zip(data["seeds"], data["seats"]):
                    opponent, teacher, _ = matchups[int(seed)]
                    name = opponents[opponent][0]
                    if seat != teacher and name != "teacher":
                        raise ValueError(f"Non-teacher label in {path} at seed {seed}")
                    hist["positions_by_opponent"][name] += 1
            if not len(data["outcome"]):
                continue
            state, actions, visits = (data[key] for key in ("state", "actions", "visits"))
            if state.shape[1] not in (42, 72) or actions.shape[1] != 36:
                raise ValueError(f"Expected supported Deep Sets features in {path}")
            action_index, offsets = data["actions_index"], data["actions_offsets"]
            arguments, argument_index = data["arguments"], data["arguments_index"]
            argument_offsets = data["arguments_offsets"]
            complexity = {name: np.diff(data[f"{name}_offsets"])
                          for name in ("entities", "relations", "arguments")}
            policy_targets = data["policy_weight"] > 0 if "policy_weight" in data else np.ones(len(state), dtype=bool)
            value_targets = data["value_weight"] > 0 if "value_weight" in data else np.ones(len(state), dtype=bool)
            if "history" in data:
                counts["positions_with_public_history"] += int(np.any(data["history"] != 0, axis=(1, 2)).sum())
                counts["timing_pair_positions"] += int(np.count_nonzero(data["timing_pair"]))
            kinds = [ACTIONS[int(np.argmax(row[:21]))] for row in actions]
            phase_columns = state[:, 8:24].argmax(axis=1) + 1
            requests = state[:, 24:42].argmax(axis=1)
            turns = np.rint(np.expm1(state[:, 0])).astype(int)
            for i, (seed, seat, outcome) in enumerate(zip(data["seeds"], data["seats"], data["outcome"])):
                seed, seat = int(seed), int(seat)
                outcome = float(outcome)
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
                turn = int(turns[i])
                stage = "early" if turn <= 8 else "late" if turn >= 30 else "middle"

                counts["positions"] += 1
                hist["phase"][phase] += 1
                hist["request"][request] += 1
                hist["turn"][turn] += 1
                hist["outcome"][int(outcome) if outcome in (-1, 0, 1) else "cutoff"] += 1
                hist["matchup"][matchup] += 1
                hist["phase_request"][f"{phase}/{request}"] += 1
                hist["positions_by_game_stage"][stage] += 1
                hist["policy_targets_by_game_stage"][stage] += int(policy_targets[i])
                hist["value_targets_by_game_stage"][stage] += int(value_targets[i])
                hist["policy_targets_by_request"][request] += int(policy_targets[i])
                hist["policy_targets_by_matchup"][matchup] += int(policy_targets[i])
                for name, sizes in complexity.items():
                    metrics[f"{name}_per_position"].append(int(sizes[i]))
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
                metrics["turn"].append(turn)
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
                local_ids = []
                arg_low, arg_high = map(int, argument_offsets[i:i+2])
                for row, index in zip(arguments[arg_low:arg_high], argument_index[arg_low:arg_high]):
                    owner, source, target, bundle, *parent = map(int, index)
                    relative_parent = local_ids[parent[0]] if parent and parent[0] >= 0 else -1
                    local_ids.append(len(args[owner]))
                    args[owner].append((source, target, bundle, relative_parent, row.tobytes()))
                    if row[0] and target >= 0:
                        targets[owner].add(target)
                sources = defaultdict(set)
                signatures = defaultdict(list)
                for j, (row, index, bindings) in enumerate(zip(actions[low:high], action_index[low:high], args)):
                    source, bundle = map(int, index)
                    if action_kinds[j] == "cast_or_activate" and source >= 0 and targets[j]:
                        sources[source, bundle].add(tuple(sorted(targets[j])))
                    ordered = tuple(bindings if argument_index.shape[1] == 5 else sorted(bindings))
                    signatures[row.tobytes(), source, bundle, ordered].append(votes[j])
                counts["different_targets_same_source"] += any(len(options) > 1 for options in sources.values())
                tied = [group for group in signatures.values() if len(group) > 1]
                counts["identical_encodings"] += bool(tied)
                counts["identical_encoding_different_visits"] += any(min(group) != max(group) for group in tied)
                counts["best_encoding_shared_with_worse"] += any(max(group) == peak > min(group) for group in tied)
                metrics["unavoidable_policy_kl"].append(sum(
                    v / total * log(v * len(group) / sum(group)) for group in tied for v in group if v))

    game_outcomes = defaultdict(Counter)
    for (matchup, seed), game in seats.items():
        teacher = mixed_teacher_seats.get((matchup, seed))
        expected_seats = {0, 1} if teacher is None else {teacher}
        if game.keys() != expected_seats or any(len(labels) != 1 for labels in game.values()):
            counts["games_missing_consistent_seats"] += 1
            continue
        first_seat = min(game)
        outcome = next(iter(game[first_seat]))
        if -1 < outcome < 0:
            if any(next(iter(labels)) != outcome for labels in game.values()):
                raise ValueError(f"Inconsistent cutoff labels in {matchup}")
            game_outcomes[matchup]["cutoff"] += 1
        else:
            first = outcome * (1 if first_seat == 0 else -1)
            if teacher is None and first != -next(iter(game[1])):
                raise ValueError(f"Inconsistent terminal labels in {matchup}")
            game_outcomes[matchup]["first_deck_win" if first == 1 else "second_deck_win" if first == -1 else "draw"] += 1
        hist["positions_per_game"][sum(sum(labels.values()) for labels in game.values())] += 1
    counts["represented_games"] = len(seats)
    if not counts["positions"]:
        raise ValueError("Cannot summarize a split with no positions")
    distributions = ("turn", "menu", "top_share", "entities_per_position", "relations_per_position", "arguments_per_position")
    return dict(counts=counts, distributions=hist, game_outcomes=game_outcomes,
                quantiles={key: quantiles(metrics[key]) for key in distributions},
                means={key: mean(values) for key, values in metrics.items()}), matchup_seeds


def replay(data, teacher, manifest, seeds_by_matchup, games_per_matchup, teacher_model, compare_encoder,
           opponent_model=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import train_native as native

    if native.digest(teacher) != manifest["native"]:
        raise ValueError("Replay must use the exact DLL that generated these examples")
    extended = manifest.get("format", 0) >= 3
    schema = manifest.get("schema", 2)
    if manifest.get("teacher_sha256") != (native.digest(teacher_model) if teacher_model else None):
        raise ValueError("Replay must use the recorded teacher checkpoint")
    if manifest.get("opponent_sha256") != (native.digest(opponent_model) if opponent_model else None):
        raise ValueError("Replay must use the recorded opponent checkpoint")
    opponents = manifest.get("opponents")
    assignments = {}
    if opponents:
        for path in data.glob("train-*.npz"):
            with np.load(path, allow_pickle=False) as shard:
                for seed, opponent, seat, starter in shard["game_matchups"]:
                    assignments[int(seed)] = opponents[int(opponent)][0], int(seat), int(starter)
    scaffold = data / (f"encoder-v{schema}.pv" if schema in native.TACTICAL_SCHEMAS
                       else "encoder-history.pv" if extended else "encoder-v2.pv")
    native.initialize(teacher.resolve(), scaffold, tuple(manifest["budget"]), extended,
                      manifest.get("teacher", "heuristic"), teacher_model.resolve() if teacher_model else None, schema,
                      opponent_model.resolve() if opponent_model else None)
    comparison = None
    if compare_encoder:
        comparison = native._library.cards_pooled_model_load(str(compare_encoder.resolve()).encode("utf-8"))
        if not comparison:
            raise ValueError(f"Unable to load comparison encoder {compare_encoder}")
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
        if opponent != "teacher" and event.actor != teacher_seat:
            return 1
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

    @native.HISTORY_OBSERVER
    def observe_extended(context, position, knowledge, pointer, _history, _flags):
        return observe(context, position, knowledge, pointer)

    total = 0
    for colors in native.PAIRINGS:
        seeds = sorted(seeds_by_matchup.get("-".join(colors), ()))
        selected = min(games_per_matchup, len(seeds))
        for i in range(selected):
            seed = seeds[len(seeds) * i // selected]
            opponent, teacher_seat, starter = assignments.get(
                seed, ("teacher", 0, (seed - manifest.get("seed", 62_000_000)) % 2))
            agents = native.match_agents(opponent, teacher_seat)
            game = native.create_game(colors, seed, starter, manifest.get("open_lists", False))
            report = native._Report()
            limits = manifest.get("match_limits", native.COLLECTION_LIMITS)
            if extended:
                ok = native.play_training_match(game, agents, report, observe_extended,
                                                manifest.get("self_play_exploration"),
                                                3 if opponent == "teacher" else 1 << teacher_seat, limits,
                                                tiered=bool(manifest.get("tiered_budgets")),
                                                cache_menus=bool(manifest.get("cache_menus")))
            else:
                ok = native._library.cards_play_training_match(c.byref(game), agents, *limits, c.byref(report), observe, None)
            if failures:
                raise RuntimeError(f"Observation failed on seed {seed}") from failures[0]
            accepted = (0, 1, 2, 3) if "cutoff_value" in manifest else (0, 1)
            if not ok or report.status not in accepted:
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
    parser.add_argument("--opponent-model", type=Path, help="recorded checkpoint for the puct-checkpoint opponent")
    parser.add_argument("--compare-encoder", type=Path, help="compare encoder support on the same replay roots")
    parser.add_argument("--replay-per-matchup", type=int, default=10)
    args = parser.parse_args()
    if args.replay_per_matchup < 1:
        parser.error("--replay-per-matchup must be positive")
    if args.compare_encoder and not args.teacher:
        parser.error("--compare-encoder requires --teacher for replay")
    manifest_path = args.data / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema"] not in (2, 4, 5):
        raise ValueError("This audit expects schema 2, 4, or 5")
    splits = {}
    seeds = {}
    for split in ("train", "validation"):
        paths = sorted(args.data.glob(f"{split}-*.npz"))
        if not paths:
            raise ValueError(f"Missing {split} shards")
        splits[split], seeds[split] = audit_split(paths, manifest.get("opponents", ()))
        print(f"{split}: {splits[split]['counts']['positions']} examples", flush=True)
    train_seeds, validation_seeds = (set.union(*seeds[split].values()) for split in ("train", "validation"))
    result = dict(manifest=manifest, manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                  shared_seeds=len(train_seeds & validation_seeds), splits=splits)
    if args.teacher:
        result["replay"] = replay(args.data, args.teacher, manifest, seeds["train"], args.replay_per_matchup,
                                  args.teacher_model, args.compare_encoder, args.opponent_model)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
