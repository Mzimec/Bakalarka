"""Tournament bridge that delegates a whole duel to the C++ library."""

from __future__ import annotations

import ctypes as c
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from game.enums import TurnPhase
from game.reporting.decision_statistics import DecisionStatistics
from game.reporting.readable_log import render_match


NATIVE_CONTROLLERS = {"native-ismcts": 0, "native-pimc": 1, "native-modular": 3}
NATIVE_SEARCH_CONTROLLERS = ("native-ismcts", "native-pimc")
_STATUS = ("win", "draw", "turn_limit", "decision_limit", "aborted", "unsupported", "error")
_ACTION = (
    "pass", "cast", "play_land", "skip_combat_card", "attack", "block", "assign_damage", "discard",
    "choose_starter", "keep", "mulligan", "put_on_bottom", "tap_mana", "concede", "activate",
    "order_trigger", "scry_keep", "scry_bottom", "scry_order", "accept_effect", "decline_effect",
    "target_trigger", "sacrifice", "choose_replacement", "order_zone_move",
    "accept_replacement", "decline_replacement", "order_player_damage", "order_damage_packet", "bind_spell_target", "choose_entry_copy",
    "choose_entry_attachment",
)
_DECISION = (
    "priority", "attackers", "blockers", "combat_damage", "discard", "starter", "mulligan", "bottom",
    "trigger_order", "scry", "optional_effect", "trigger_target", "choose_move", "replacement", "replacement_order",
    "replacement_acceptance", "damage_order", "spell_target", "entry_copy", "entry_attachment",
)
_CAPACITY = 256


class _GameConfig(c.Structure):
    _fields_ = [
        ("seed", c.c_uint32), ("starting_player", c.c_int32), ("starting_life", c.c_int32),
        ("opening_hand_size", c.c_int32), ("minimum_deck_size", c.c_int32), ("maximum_copies", c.c_int32),
        ("deck_size", c.c_int32 * 2), ("definitions", c.c_int32 * _CAPACITY), ("menu_flags", c.c_int32), ("copy_entries", c.c_int32), ("event_programs", c.c_int32),
    ]


class _Agent(c.Structure):
    _fields_ = [*((name, c.c_int32) for name in ("backend", "selection", "worlds", "iterations", "depth", "settlement_steps")),
                ("model", c.c_void_p)]


class _Report(c.Structure):
    _fields_ = [
        ("status", c.c_int32), ("turn", c.c_int32), ("lost_players", c.c_int32),
        ("decisions", c.c_int32 * 2), ("searches", c.c_int32 * 2),
        ("trajectories", c.c_int64 * 2), ("advances", c.c_int64 * 2),
    ]


class _Action(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("kind", "card", "target", "ability", "second_target", "cost_card")]

class _RootStatistic(c.Structure):
    _fields_ = [("action", _Action), ("visits", c.c_int32), ("mean_value", c.c_double)]


class _Event(c.Structure):
    _fields_ = [
        *((name, c.c_int32) for name in ("turn", "phase", "decision", "actor", "options")),
        ("action", _Action), ("elapsed_ns", c.c_int64),
        *((name, c.c_int32) for name in ("trajectories", "advances", "nodes", "covered_actions", "root_actions")),
        ("root_statistics", c.POINTER(_RootStatistic)), ("root_statistics_count", c.c_size_t),
        *((name, c.c_int32) for name in ("neural_priors", "heuristic_priors", "neural_values", "heuristic_values")),
        *((name, c.c_int32) for name in (
            "history_attempts", "history_advances", "history_worlds", "history_candidates", "history_draws")),
    ]


_Observer = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(_Event))


def native_agents(players):
    return tuple(player.controller.get("type") in NATIVE_CONTROLLERS for player in players)


NATIVE_SELECTIONS = ("uct", "puct", "heuristic_puct", "neural_puct")


def _agent(config):
    if config["type"] == "native-modular":
        if config.keys() != {"type"}:
            raise ValueError("Native modular uses its built-in heuristic settings")
        return _Agent(NATIVE_CONTROLLERS["native-modular"], 0, 0, 0, 0, 0)
    names = {"type", "worlds", "iterations", "depth", "selection", "settlement_steps", "pooled_model"}
    extra = config.keys() - names
    if extra:
        raise ValueError(f"Unknown native search settings: {', '.join(sorted(extra))}")
    selection = config.get("selection", "uct")
    if selection not in NATIVE_SELECTIONS:
        raise ValueError(f"Native selection must be one of {', '.join(NATIVE_SELECTIONS)}")
    if selection == "neural_puct" or "pooled_model" in config:
        model = config.get("pooled_model")
        if (selection != "neural_puct" or config["type"] != "native-ismcts"
                or not isinstance(model, str) or not model):
            raise ValueError("Native neural_puct requires native-ismcts and a pooled_model file")
    limits = (("worlds", 4, 1, 64), ("iterations", 128, 1, 1_000_000),
              ("depth", 8, 1, 128), ("settlement_steps", 8, 0, 64))
    numbers = []
    for name, default, low, high in limits:
        number = config.get(name, default)
        if type(number) is not int or not low <= number <= high:
            raise ValueError(f"Native {name} must be an integer in [{low}, {high}]")
        numbers.append(number)
    if numbers[1] < numbers[0]:
        raise ValueError("Native iterations must cover at least one trajectory per world")
    return _Agent(NATIVE_CONTROLLERS[config["type"]], NATIVE_SELECTIONS.index(selection), *numbers)


class _PooledModel:
    def __init__(self, library, path):
        self.handle = None
        load = library.cards_pooled_model_load
        load.argtypes, load.restype = (c.c_char_p,), c.c_void_p
        self.destroy = library.cards_pooled_model_destroy
        self.destroy.argtypes, self.destroy.restype = (c.c_void_p,), None
        self.handle = load(str(Path(path).resolve()).encode("utf-8"))
        if not self.handle:
            raise ValueError(f"Cannot load native policy/value model at {path}")

    def __del__(self):
        if self.handle:
            self.destroy(self.handle)


class NativeTournament:
    """Validate deck/controller configuration once and reuse the same DLL for the tournament."""

    def __init__(self, library: Path, players):
        self.players = players
        self.agents = (_Agent * 2)(*(_agent(player.controller) for player in players))
        self.library = c.CDLL(str(library.resolve()))
        self.library.cards_priority_abi_version.argtypes = ()
        self.library.cards_priority_abi_version.restype = c.c_int
        if self.library.cards_priority_abi_version() != 36:
            raise ValueError("Native tournament requires the compiled Cards ABI 36")
        if any(player.controller["type"] == "native-modular" for player in players):
            if not hasattr(self.library, "cards_modular_choose"):
                raise ValueError("Rebuild Cards/native for native-modular support")
        try:
            definition_id = self.library.cards_definition_id
            self.play = self.library.cards_play_match
        except AttributeError as exc:
            raise ValueError("The Cards library predates native tournaments. Rebuild Cards/native.") from exc
        definition_id.argtypes = (c.c_char_p, c.c_size_t)
        definition_id.restype = c.c_int
        self.play.argtypes = (c.POINTER(_GameConfig), c.POINTER(_Agent), c.c_int, c.c_int,
                              c.POINTER(_Report), _Observer, c.c_void_p, c.c_int32)
        self.play.restype = c.c_int

        definitions = []
        self.game = _GameConfig(0, 0, 20, 7, 60, 4)
        for index, player in enumerate(players):
            self.game.deck_size[index] = player.deck.size
            for name, count in player.deck.cards:
                encoded = name.encode("utf-8")
                kind = definition_id(encoded, len(encoded))
                if not kind:
                    raise ValueError(f"{player.deck.name}: missing native definition for {name}")
                if len(definitions) + count > _CAPACITY:
                    raise ValueError("The two decks exceed the native card capacity")
                definitions.extend([kind] * count)
        self.game.definitions[:len(definitions)] = definitions
        self._models = {}
        for i, player in enumerate(players):
            path = player.controller.get("pooled_model")
            if path:
                if path not in self._models:
                    self._models[path] = _PooledModel(self.library, path)
                self.agents[i].model = self._models[path].handle

    def run(self, output, *, seed, starting_player, max_turns, max_decisions, collect_decision_stats):
        from game.simulation.match_runner import MatchLog, MatchResult

        colors = tuple(player.deck.name for player in self.players)
        stats = DecisionStatistics() if collect_decision_stats else None
        if not 0 <= seed <= 0xFFFFFFFF or max(max_turns, max_decisions) > 0x7FFFFFFF:
            raise ValueError("Seed or run limits are outside the native integer range")
        log = MatchLog(output) if output is not None else None
        errors = []
        started = perf_counter()

        def record(_context, pointer):
            try:
                event = pointer.contents
                player = self.players[event.actor]
                if stats is not None:
                    stats.record(event.actor, player.name, player.controller["type"], "native", {
                        "request_type": _DECISION[event.decision],
                        "status": "success",
                        "elapsed_ns": event.elapsed_ns,
                        "options_observed": event.options,
                        "option_space_size": event.options,
                        "auto_pass": event.options == 1 and event.action.kind == 0,
                    })
                if log is not None:
                    phase = "SETUP" if not event.turn else TurnPhase(event.phase).name
                    action = event.action
                    root = []
                    for index in range(event.root_statistics_count):
                        row = event.root_statistics[index]
                        root.append({
                            "action": {name: getattr(row.action, name) for name, _ in _Action._fields_},
                            "visits": row.visits,
                            "mean_value": row.mean_value if row.visits else None,
                        })
                    log.write("decision", turn=event.turn, phase=phase, player=player.name,
                              decision=_ACTION[action.kind], details={
                                  "card_slot": action.card, "target": action.target, "ability": action.ability,
                                  "second_target": action.second_target, "cost_card": action.cost_card,
                                  "options": event.options, "elapsed_ns": event.elapsed_ns,
                                  "trajectories": event.trajectories, "advances": event.advances, "nodes": event.nodes,
                                  "covered_actions": event.covered_actions, "root_actions": event.root_actions,
                                  "root_statistics": root,
                                  "neural_priors": event.neural_priors, "heuristic_priors": event.heuristic_priors,
                                  "neural_values": event.neural_values, "heuristic_values": event.heuristic_values,
                                  "history_attempts": event.history_attempts, "history_advances": event.history_advances,
                                  "history_worlds": event.history_worlds,
                                  "history_candidates": event.history_candidates, "history_draws": event.history_draws,
                              })
                return 1
            except (Exception, KeyboardInterrupt) as exc:
                errors.append(exc)
                return 0

        try:
            if log is not None:
                log.write("match", colors=colors, seed=seed, starting_player=starting_player,
                          max_turns=max_turns, max_decisions=max_decisions,
                          agent=[p.controller["type"] for p in self.players],
                          decklists=[{"name": p.deck.name, "cards": p.deck.cards} for p in self.players],
                          metadata={"engine": "cpp", "controllers": [p.controller for p in self.players]})
            self.game.seed = seed
            self.game.starting_player = starting_player
            report = _Report()
            observer = _Observer(record) if stats is not None or log is not None else _Observer()
            ok = self.play(c.byref(self.game), self.agents, max_turns, max_decisions,
                           c.byref(report), observer, None, int(log is not None))
            status = _STATUS[report.status] if ok else "error"
            winner = 1 if status == "win" and report.lost_players == 1 else 0 if status == "win" else None
            error = (f"{type(errors[0]).__name__}: {errors[0]}" if errors else {
                "error": "Native engine rejected the match or its current decision",
                "unsupported": "Deck or initial game is outside the native ruleset",
                "decision_limit": "Native per-player decision limit reached",
            }.get(status))
            result = MatchResult(colors, seed, starting_player, status,
                                 None if winner is None else self.players[winner].name,
                                 winner, report.turn, sum(report.decisions), output.name if output else None,
                                 error, perf_counter() - started,
                                 decision_timing=stats.summary() if stats else [],
                                 search_diagnostics=[{
                                     "player": index, "agent": player.controller["type"],
                                     "searches": report.searches[index], "trajectories": report.trajectories[index],
                                     "advances": report.advances[index],
                                 } for index, player in enumerate(self.players)])
            if log is not None:
                log.write("result", **asdict(result))
        finally:
            if log is not None:
                log.close()
        if output is not None:
            render_match(output)
        return result
