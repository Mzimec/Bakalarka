"""Compare a native priority window with the Python rules and time native UCT."""

import argparse
import ctypes as c
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

from game.ai.agents.decision_maker import DecisionMaker, DecisionResult
from game.cards.control_cards import control_catalog
from game.cards.rule_catalog import APPENDED_RULE_CARDS, COUNTERSPELL, OPT, RULE_CARDS, SUPREME_VERDICT
from game.cards.starter_cards import RED_GOBLIN, starter_catalog
from game.cards.starter_support import lost_life_this_turn
from game.enums import CardType, CounterType, ManaType, TurnPhase, ZoneType
from game.game_actions.data_structs.ability import TriggerAbilityDefinition
from game.game_actions.data_structs.game_action import (
    AbilityAction, ConcedeAction, ManaAbilityAction, PassPriorityAction, ResolutionContext, StackItem,
)
from game.game_actions.generation.decision_abstraction.policies import PriorityGenerationPolicy
from game.game_actions.generation.decision_abstraction.requests import (
    AbilityDecisionRequest, AbilityResolutionRequest, DeclareAttackersRequest, DeclareBlockersRequest,
    DiscardRequest, PriorityDecisionRequest,
)
from game.game_actions.generation.decision_abstraction.auxiliary import (
    CombatDamageRequest, OptionalEffectRequest, ReplacementAcceptanceOption, ReplacementAcceptanceRequest,
    ReplacementOption, ReplacementOrderOption, ReplacementOrderRequest, ReplacementRequest,
    ScryRequest, TriggerOrderOption, TriggerOrderRequest,
)
from game.game_actions.resolution.action_processor import ActionProcessor
from game.game_actions.resolution.event_bus import EventBus, TriggerProcessor
from game.game_actions.resolution.operation_executor import OperationExecutor
from game.game_actions.resolution.replacement_effects import (
    ReplacementEffectDefinition, damage_multiplier, prevent_damage, replace_zone,
)
from game.game_actions.resolution.resolution_engine import ResolutionEngine
from game.game_loop.game_loop import GameLoop, PriorityWindow, PriorityWindowContext
from game.game_state import Card, Player, State
from game.operations.card_operations import DamageCreatureOperation, DamagePlayerOperation, DrawCardOperation, MoveCardOperation
from game.rules.lands import LandPlayAction
from game.stat_type import STAT_KEYWORDS
from native.tools.catalog.generate_rule_catalog import needs_choice_template

CAPACITY = 256
KIND = {name: index for index, name in enumerate((
    "Mountain", "Island", "Shock", COUNTERSPELL.name, "Plains", "Swamp", "Forest",
    "Serra Angel", "Pacifism", "Sworn Guardian", "Nest Robber", "Sentinel Spider", "Fencing Ace", "Typhoid Rats",
    "Spiritual Guardian",
    "Hallowed Priest", "Impassioned Orator", "Angel of Vitality", "Jungle Delver", "Molten Ravager", OPT.name,
    "Wildwood Patrol", "Volcanic Dragon", "Gigantosaurus", "Rumbling Baloth",
    "Unsummon", "Murder", "Cruel Cut", "Stony Strength", "Inescapable Blaze", "Cloudkin Seer", "Vampire Opportunist",
    "Goblin Gang Leader", "Goblin Gathering", "Tin Street Cadet", "Confront the Assault", "Goblin", "Spirit",
    "Leonin Warleader", "Cat",
    "Burn Bright", "Winged Words", "Overflowing Insight", "Sanitarium Skeleton",
    "Siege Dragon", "Wall of Runes", "Raid Bombardment", "Ogre Battledriver", "Moorland Inquisitor",
    "Goblin Tunneler", "Frilled Sea Serpent", "Tactical Advantage", "Glint", "Unlikely Aid", "Compound Fracture",
    "Storm Strike", "Angelic Reward", "Epic Proportions", "Waterknot",
    "Charmed Stray", "Baloth Packhunter", "Goring Ceratops", "Bond of Discipline", SUPREME_VERDICT.name,
    "Woodland Mystic", "Ilysian Caryatid",
    "Nightmare", "Windstorm Drake", "Warden of Evos Isle", "Waterkin Shaman", "Rampaging Brontodon",
    "Sleep", "Prized Unicorn",
    "Immortal Phoenix", "Malakir Cullblade", "Colossal Majesty", "Inspiring Commander",
    "Soulblade Djinn", "Savage Gorger", "Angelic Guardian",
    "Octoprophet", "Rabid Bite", "Mardu Outrider", "Windreader Sphinx", "World Shaper",
    "Skeleton Archer", "Soulhunter Rakshasa", "Riddlemaster Sphinx", "Affectionate Indrik",
    "Bad Deal", "Demon of Loathing",
    "Goblin Trashmaster", "Eternal Thirst", "Sengir Vampire",
    *(rule.name for rule in APPENDED_RULE_CARDS),
), 1)}
ZONE = {zone: value for value, zone in enumerate(
    (ZoneType.DECK, ZoneType.HAND, ZoneType.BATTLEFIELD, ZoneType.STACK, ZoneType.GRAVEYARD, ZoneType.EXILE), 1
)}
PASS = (0, -1, -1)
COLORS = (ManaType.WHITE, ManaType.BLUE, ManaType.BLACK, ManaType.RED, ManaType.GREEN)
POLICY = PriorityGenerationPolicy(include_mana=False, include_concede=False, equivalence=None)
CATALOG = {**starter_catalog(), **control_catalog()}
UNSUPPORTED_ACTION_TEMPLATES = frozenset(rule.name for rule in RULE_CARDS if needs_choice_template(rule))
ABILITY_INDEX = {"siege_dragon_attack": 1, "shaper_dies": 1}
TARGETED_TRIGGERS = {"archer_enter", "rakshasa_enter", "riddlemaster_enter", "indrik_enter"}
GOBLINS = {"Goblin", "Goblin Gang Leader", "Goblin Trashmaster", "Goblin Tunneler", "Tin Street Cadet"}
DEFENDER_BINDINGS = {"warleader_attack", "siege_dragon_attack", "raid_attack"}
KEYWORDS = {name: 1 << index for index, name in enumerate((
    "flying", "reach", "vigilance", "haste", "first strike", "double strike", "deathtouch", "trample", "lifelink", "defender",
    "unblockable", "indestructible", "hexproof", "can't block", "must be blocked by all",
))}
KEYWORDS["can't be blocked"] = KEYWORDS["unblockable"]
AURA_MODIFIERS = {
    "Angelic Reward": (3, frozenset({"flying"})),
    "Epic Proportions": (5, frozenset({"trample"})),
    "Pacifism": (0, frozenset({"can't block"})),
    "Eternal Thirst": (0, frozenset({"lifelink"})),
}
SCRY_COUNTERS = {"Opt": 1, "Storm Strike": 2}
CASES = ("lethal_shock", "answered_shock", "cast_guardian", "cast_angel",
         "aura_damage", "aura_fizzles", "land_play", "upkeep", "full_roster", "etb_guardian", "mana_actions",
         "activated_delver", "ability_chain", "ability_order", "vitality_threshold",
         "unsummon_aura", "murder_response", "cut_response", "uncounterable_blaze", "vampire_activation",
         "token_leader", "token_gathering", "token_reuse", "burn_bright", "skeleton_recursion",
         "siege_enters", "battledriver_departed", "tunneler_target", "serpent_unblockable",
         "glint_response", "unlikely_aid", "compound_fracture", "reward_aura",
         "stray_counters", "packhunter_counters", "supreme_verdict", "verdict_missing_blue",
         "mystic_payment", "caryatid_menu_one", "caryatid_menu_two", "caryatid_bundle", "caryatid_multicolor",
         "nightmare_swamps", "nightmare_zero", "shaman_flying", "phoenix_death", "cullblade_batch", "djinn_cast",
         "archer_trigger", "rakshasa_trigger", "sphinx_trigger", "sphinx_no_target", "indrik_trigger",
         "goblin_lord", "eternal_thirst", "eternal_thirst_batch", "eternal_thirst_token", "sengir_history")
COMBAT_CASES = ("combat_trade", "combat_flying", "combat_split", "combat_block_removed",
                "combat_attacker_removed", "combat_controlled", "combat_restrictions", "combat_double_strike",
                "combat_first_hit", "combat_deathtouch", "combat_ravager", "combat_trample", "combat_trample_unblocked",
                "cadet_blocked", "confront_tokens", "warleader_lifelink", "warleader_lki",
                "siege_attack", "siege_lifelink", "siege_wall", "siege_wall_response", "raid_attacks", "battledriver_entry",
                "moorland_first_strike", "moorland_late_first_strike", "tactical_block", "epic_trample",
                "ceratops_double_strike", "bond_lifelink", "drake_flying", "brontodon_attack", "unicorn_blocks",
                "guardian_declared_group", "sengir_combat")
TURN_CASES = ("turn_cycle", "discard_boundary", "mana_expiry", "opt_scry", "opt_empty", "cloudkin_draw", "visionary_draw",
              "winged_discount", "overflow_target", "wall_scry", "storm_scry", "waterknot_untap", "warden_discount",
              "sleep_untap", "tunneler_sickness", "majesty_draw", "majesty_lost_power", "commander_draw",
              "gorger_life_loss", "gorger_quiet", "octoprophet_scry", "octoprophet_short_scry",
              "rabid_bite", "mardu_discard", "mardu_empty_cost", "windreader_optional", "world_shaper",
              "bad_deal", "bad_deal_short", "bad_deal_failed_draw", "demon_sacrifice") + COMBAT_CASES


class CardRow(c.Structure):
    _fields_ = [(field, c.c_int32) for field in (
        "kind", "owner", "zone", "tapped", "revision", "damage", "attached_to", "next_in_library",
        "controlled_since", "combat_flags", "blocking_card", "assigned_damage",
        "discard_selected",
        "plus_counters", "temporary_power", "temporary_keywords", "early_damage", "temporary_toughness", "skip_untap",
        "control_changed", "copied_kind",
    )]


class TriggerFacts(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("kind", "power", "toughness", "keywords", "counters", "damage", "tapped", "types")]


class StackRow(c.Structure):
    _fields_ = [(field, c.c_int32) for field in (
        "card", "target", "target_revision", "kind", "ability", "event_subject", "event_revision", "source_revision",
        "second_target", "second_revision", "controller_override",
    )] + [("source_facts", TriggerFacts)]


class TriggerRow(c.Structure):
    _fields_ = [(field, c.c_int32) for field in (
        "card", "ability", "event_subject", "source_revision", "event_revision", "controller_override",
    )] + [("source_facts", TriggerFacts)]


class ReplacementSource(c.Structure):
    _fields_ = [("slot", c.c_int32), ("revision", c.c_int32), ("active_zones", c.c_uint32)]


class EntryCondition(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("required_types", "excluded_types", "minimum_counters",
                                                "maximum_counters_plus_one", "tap", "self_only")]


class EventInstruction(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("op", "input", "value")]


class EventProgram(c.Structure):
    _fields_ = [("offset", c.c_int32), ("size", c.c_int32)]


class ZoneReplacement(c.Structure):
    _fields_ = [*((field, c.c_int32) for field in ("requested", "destination", "controller", "uses", "priority", "optional")),
                ("provider", ReplacementSource), ("source_zone", c.c_int32),
                ("transform", c.c_int32), ("amount", c.c_int32), ("entry_condition", EntryCondition),
                ("program", EventProgram)]


class DamageCondition(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("minimum", "maximum", "origin", "controller")]


class PlayerEventReplacement(c.Structure):
    _fields_ = [*((field, c.c_int32) for field in ("transform", "player", "amount", "uses", "budget",
                                                "priority", "optional", "expires_turn", "creature", "creature_revision")),
                ("provider", ReplacementSource), ("condition", DamageCondition), ("damage_targets", c.c_int32),
                ("program", EventProgram)]


class ReplacementFrame(c.Structure):
    _fields_ = [
        *[(field, c.c_int32) for field in ("decision", "actor", "card", "requested_zone", "origin", "choice_count",
                                          "selected_rule", "player_event", "event_amount", "damage_target",
                                          "other_damage_source")],
        ("action", c.c_int32 * 6), ("entry", c.c_int32 * 5),
        ("options", c.c_uint32 * (CAPACITY // 32)), ("choices", c.c_uint32 * 1024),
    ]


class LayerChange(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("layer", "power", "toughness", "grant", "remove")] + [
        ("tag", c.c_uint32), ("dependencies", c.c_uint32)
    ]


class BoundLayerChange(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("target", "revision", "until_cleanup")] + [("change", LayerChange), ("base_controller", c.c_int32), ("dependency_group", c.c_int32)] + [
        (name, c.c_int32) for name in ("required_types", "excluded_types", "selector_controller")
    ]


class PositionImage(c.Structure):
    _fields_ = [
        ("life", c.c_int32 * 2),
        ("mana", (c.c_int32 * 2) * len(COLORS)),
        *[(field, c.c_int32) for field in ("active", "priority", "passes", "closed", "card_count", "stack_size")],
        ("main_phase", c.c_int32),
        ("lands_played", c.c_int32 * 2),
        *[(field, c.c_int32) for field in ("phase", "turn", "skip_first_draw", "lost_players")],
        ("library_top", c.c_int32 * 2),
        *[(field, c.c_int32) for field in (
            "decision", "decision_card", "damage_source", "decision_remaining", "had_attackers",
        )],
        *[(field, c.c_int32) for field in ("opening_hand_size", "setup_actor", "setup_pending", "setup_redraw")],
        ("mulligans", c.c_int32 * 2),
        ("random_seed", c.c_int32),
        ("random_cursor", c.c_int32),
        ("menu_flags", c.c_int32),
        ("trigger_player", c.c_int32),
        ("resolving_card", c.c_int32),
        ("program_counter", c.c_int32),
        ("resolving_target", c.c_int32),
        ("pending_size", c.c_int32),
        ("cast_resume_player", c.c_int32),
        ("life_lost_this_turn", c.c_int32),
        ("resolving_source_revision", c.c_int32),
        ("resolving_target_revision", c.c_int32),
        ("failed_draw_players", c.c_int32),
        ("resolving_controller_override", c.c_int32),
        ("zone_replacement_count", c.c_int32),
        ("zone_replacements", ZoneReplacement * 8),
        ("player_replacement_count", c.c_int32),
        ("player_replacements", PlayerEventReplacement * 8),
        ("replacement", ReplacementFrame), ("resolving_facts", TriggerFacts),
        ("layer_change_count", c.c_int32), ("type_layer_count", c.c_int32), ("dynamic_type_count", c.c_int32), ("layer_changes", BoundLayerChange * 16),
        ("copy_entries", c.c_int32),
        *((field, c.c_int32) for field in ("draft_spell", "draft_mode", "draft_count")),
        ("event_programs", c.c_int32), ("event_code_count", c.c_int32),
        ("cards", CardRow * CAPACITY),
        ("stack", StackRow * CAPACITY),
        ("pending", TriggerRow * CAPACITY),
        ("extra_bindings", c.c_int32 * CAPACITY),
        ("bottom_draft", c.c_int32 * CAPACITY),
        ("damage_history", (c.c_uint32 * (CAPACITY // 32)) * CAPACITY),
        ("event_code", EventInstruction * 512),
        ("draft_bindings", c.c_int32 * (CAPACITY + 2)),
    ]


class Action(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("kind", "card", "target", "ability", "second_target", "cost_card")]

    def __init__(self, kind=0, card=0, target=0, ability=0, second_target=-1, cost_card=-1):
        super().__init__(kind, card, target, ability, second_target, cost_card)

    def key(self):
        base = self.kind, self.card, self.target
        if self.second_target != -1 or self.cost_card != -1:
            return (*base, self.ability, self.second_target, self.cost_card)
        return (*base, self.ability) if self.ability else base


class SearchResult(c.Structure):
    _fields_ = [
        ("choice", Action),
        *[(field, c.c_int32) for field in ("trajectories", "nodes", "advances", "max_undo")],
    ]


class ActionPrior(c.Structure):
    _fields_ = [("action", Action), ("probability", c.c_double)]


class BattlefieldEntry(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("controller", "tapped", "plus_counters", "copied_kind", "attached_to")]

    def __init__(self, controller=-1, tapped=0, plus_counters=0, copied_kind=0, attached_to=-1):
        super().__init__(controller, tapped, plus_counters, copied_kind, attached_to)


def load_library(path):
    dll = c.CDLL(str(path.resolve()))
    dll.cards_priority_abi_version.argtypes = ()
    dll.cards_priority_abi_version.restype = c.c_int
    if dll.cards_priority_abi_version() != 36:
        raise ValueError("Expected native priority ABI version 36")
    p = c.c_void_p
    signatures = {
        "abi_version": (c.c_int,),
        "create": (p, c.POINTER(PositionImage)),
        "destroy": (None, p),
        "image": (None, p, c.POINTER(PositionImage)),
        "permanent_types": (c.c_int32, p, c.c_int32),
        "hash": (c.c_uint64, p),
        "recompute_hash": (c.c_uint64, p),
        "mark": (c.c_size_t, p),
        "undo": (c.c_int, p, c.c_size_t),
        "actions": (c.c_size_t, p, c.POINTER(Action), c.c_size_t),
        "action_priors": (c.c_size_t, p, c.POINTER(ActionPrior), c.c_size_t),
        "apply": (c.c_int, p, Action),
        "move_card": (c.c_int, p, c.c_int, c.c_int),
        "enter_battlefield": (c.c_int, p, c.c_int, c.POINTER(BattlefieldEntry)),
        "change_control": (c.c_int, p, c.c_int, c.c_int),
        "install_zone_replacement": (c.c_int, p, c.POINTER(ZoneReplacement)),
        "install_player_replacement": (c.c_int, p, c.POINTER(PlayerEventReplacement)),
        "install_player_program": (c.c_int, p, c.POINTER(PlayerEventReplacement), c.POINTER(EventInstruction), c.c_size_t),
        "install_zone_program": (c.c_int, p, c.POINTER(ZoneReplacement), c.POINTER(EventInstruction), c.c_size_t),
        "search": (c.c_int, p, c.c_int, c.c_int, c.POINTER(SearchResult)),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(dll, "cards_priority_" + name)
        function.restype = result
        function.argtypes = arguments
        setattr(dll, name, function)
    return dll


class DecisionReached(Exception):
    def __init__(self, actions, stop=0):
        self.actions = actions
        self.stop = stop


def target_binding(binding, card_ids, token_offsets=None, *, slot=None):
    if not binding:
        return -1, 0
    slots = binding.values() if slot is None else (binding[slot],)
    target, = (target for inner in slots for group in inner.values() for target in group)
    if isinstance(target, Player):
        return CAPACITY + target.idx, 0
    if isinstance(target, StackItem):
        target = target.action_resolution.context.source
    offset = token_offsets.get(id(target), 0) if token_offsets else 0
    return card_ids[id(target)], binding.zone_revisions[id(target)] + offset


def controller_override(source, controller):
    return controller.idx + 1 if controller is not source.owner else 0


class TokenReferenceState(State):
    """Associate Python token incarnations with native slot IDs in entry order."""

    def __init__(self, players, **kwargs):
        self.token_slots = []
        self.token_offsets = {}
        self.card_ids = {}
        self.roster = 0
        super().__init__(players, **kwargs)

    def register_card(self, card):
        super().register_card(card)
        if not card.is_token:
            return
        for slot, previous in enumerate(self.token_slots):
            if previous._game_state is not self and previous not in self.combat.blockers.values():
                self.token_offsets[id(card)] = self.token_revision(previous)
                self.token_slots[slot] = card
                break
        else:
            slot = len(self.token_slots)
            self.token_slots.append(card)
        self.card_ids[id(card)] = self.roster + slot

    def token_revision(self, card):
        return self.token_offsets.get(id(card), 0) + card.zone_revision


class ReferenceTriggerProcessor(TriggerProcessor):
    def __init__(self, engine, controller):
        super().__init__(engine)
        self.controller = controller

    def process(self, state, triggers):
        previous = self.controller.waiting_triggers
        self.controller.waiting_triggers = tuple(triggers)
        try:
            return super().process(state, triggers)
        finally:
            self.controller.waiting_triggers = previous

    resolve = process


class ReferenceResolutionEngine(ResolutionEngine):
    def __init__(self, controller):
        super().__init__(OperationExecutor(), EventBus())
        self._trigger_resolver = ReferenceTriggerProcessor(self, controller)
        self.controller = controller

    def resolve(self, state, resolution):
        previous = self.controller.resolving_context
        self.controller.resolving_context = getattr(resolution, "action_resolution", resolution).context
        try:
            return super().resolve(state, resolution)
        finally:
            self.controller.resolving_context = previous


class ScriptedController(DecisionMaker):
    def __init__(self, prefix, menu_flags):
        self.prefix = iter(prefix)
        self.card_ids = {}
        self.consumed = 0
        self.decision = 0
        self.cursor = 0
        self.damage_source = 0
        self.remaining = 0
        self.drafted_declarations = {}
        self.drafted_damage = {}
        self.drafted_discards = set()
        self.trigger_player = 0
        self.cast_resume_player = 0
        self.pending_triggers = []
        self.waiting_triggers = ()
        self.drafted_triggers = []
        self.ordered_triggers = ()
        self.resolving_card = 0
        self.program_counter = 0
        self.resolving_target = 0
        self.resolving_source_revision = 0
        self.resolving_target_revision = 0
        self.resolving_controller_override = 0
        self.resolving_context = None
        self.policy = (PriorityGenerationPolicy(include_mana=bool(menu_flags & 1), include_concede=bool(menu_flags & 2),
                                                equivalence=None) if menu_flags else POLICY)

    def _validated_decision(self, request):
        if isinstance(request, TriggerOrderRequest):
            # The replay already drafts one trigger at a time, for any group size.
            return self._trigger_order(request)
        if isinstance(request, ReplacementOrderRequest):
            # Use input order for simultaneous operations in the supported catalogue.
            return DecisionResult(ReplacementOrderOption(request.candidates))
        return super()._validated_decision(request)

    def _decide(self, request):
        if isinstance(request, DeclareAttackersRequest):
            return self._declaration(request, True)
        if isinstance(request, DeclareBlockersRequest):
            return self._declaration(request, False)
        if isinstance(request, CombatDamageRequest):
            return self._damage(request)
        if isinstance(request, ReplacementRequest):
            assert all(effect.definition.key == "vitality_gain" for effect in request.candidates)
            return DecisionResult(next(iter(request.options)))
        if isinstance(request, OptionalEffectRequest):
            context = request.context
            source = self.card_ids[id(context.source)]
            self.decision = 10
            self.resolving_card = source + 1
            self.resolving_controller_override = controller_override(context.source, context.controller)
            self.program_counter = ABILITY_INDEX.get(context.ability.key, 0) + 1
            self.resolving_source_revision = context.source_revision
            target, revision = target_binding(context.targets, self.card_ids, request.state.token_offsets)
            self.resolving_target = target + 1
            self.resolving_target_revision = revision
            self.remaining = 0
            options = {(19 if option.accept else 20, source, -1): option for option in request.options}
            result = DecisionResult(options[self._next(options)])
            self.decision = self.resolving_card = self.program_counter = 0
            self.resolving_source_revision = self.resolving_target = self.resolving_target_revision = 0
            self.resolving_controller_override = 0
            return result
        if isinstance(request, ScryRequest):
            if not request.candidates:
                option, = request.options
                return DecisionResult(option)
            top = request.candidates[0]
            count = len(request.candidates)
            resolving = self.resolving_context
            self.decision = 9
            self.resolving_card = self.card_ids[id(resolving.source)] + 1
            self.resolving_controller_override = controller_override(resolving.source, resolving.controller)
            self.program_counter = SCRY_COUNTERS[resolving.source.name] if resolving.ability.is_spell else 0
            self.resolving_target = target_binding(resolving.targets, self.card_ids)[0] + 1
            self.remaining = count
            if count == 1:
                options = {(16 if option.top else 17, self.card_ids[id(top)], -1): option for option in request.options}
            else:
                ranks = {order: rank for rank, order in enumerate(permutations(map(id, request.candidates)))}
                options = {(18, self.card_ids[id(top)], ranks[tuple(map(id, (*option.top, *option.bottom)))] * (count + 1)
                            + len(option.top)): option for option in request.options}
            result = DecisionResult(options[self._next(options)])
            self.decision = self.resolving_card = self.program_counter = self.resolving_target = self.remaining = 0
            self.resolving_controller_override = 0
            return result
        if isinstance(request, AbilityDecisionRequest):
            if request.ability.definition.key in TARGETED_TRIGGERS:
                return self._trigger_target(request)
            option, = request.options
            return DecisionResult(option)
        if isinstance(request, DiscardRequest):
            return self._discard(request)
        if isinstance(request, AbilityResolutionRequest):
            return self._discard(request)
        if not isinstance(request, PriorityDecisionRequest):
            raise AssertionError(f"Unexpected request {type(request).__name__}")
        self.decision = self.cursor = self.damage_source = self.remaining = 0
        self.drafted_damage.clear()
        options = {}
        for option in request.option_space(self.policy):
            if isinstance(option, PassPriorityAction):
                action = PASS
            elif isinstance(option, ManaAbilityAction):
                source = self.card_ids[id(option.source)]
                if option.source.name == "Woodland Mystic":
                    action = (14, source, -1)
                elif option.source.name == "Ilysian Caryatid":
                    color = COLORS.index(ManaType[option.ability.key.removeprefix("mana_").upper()])
                    action = (14, source, -1, color) if color else (14, source, -1)
                else:
                    action = (12, source, -1)
            elif isinstance(option, ConcedeAction):
                action = (13, 0, -1)
            elif isinstance(option, AbilityAction):
                source = self.card_ids[id(option.source)]
                binding = option.action_generator.binding
                if option.source.name == "Rabid Bite":
                    target, _ = target_binding(binding, self.card_ids, slot="own")
                    second, _ = target_binding(binding, self.card_ids, slot="other")
                    action = (1, source, target, 0, second, -1)
                elif option.source.name == "Return to Nature":
                    slots = ("artifact", "enchantment", "graveyard_card")
                    mode, slot = next((i, slot) for i, slot in enumerate(slots, 1) if slot in binding)
                    target, _ = target_binding(binding, self.card_ids, slot=slot)
                    action = Action(1, source, target, mode << 16).key()
                elif option.source.name == "Layer Ritual":
                    mode = int(option.ability.key.rsplit(":", 1)[-1])
                    target, _ = target_binding(binding, self.card_ids, slot="reshaped")
                    second = target_binding(binding, self.card_ids, slot="struck")[0] if "struck" in binding else -1
                    action = Action(1, source, target, mode << 16, second).key()
                elif option.source.name == "Mardu Outrider":
                    discarded, _ = target_binding(option.cost_generator.binding, self.card_ids, slot="discard")
                    action = (1, source, -1, 0, -1, discarded)
                else:
                    target, _ = target_binding(binding, self.card_ids)
                    action = (1 if option.ability.is_spell else 14, source, target)
            elif isinstance(option, LandPlayAction):
                action = (2, self.card_ids[id(option.card)], -1)
            else:
                raise AssertionError(f"Unexpected option {type(option).__name__}")
            assert action not in options, action
            options[action] = option
        return DecisionResult(options[self._next(options)])

    def _next(self, options):
        next_action = next(self.prefix, None)
        if next_action is None:
            raise DecisionReached(options)
        assert next_action in options, (next_action, options)
        self.consumed += 1
        return next_action

    def _declaration(self, request, attacks):
        self.drafted_declarations.clear()
        self.decision = 1 if attacks else 2
        choices = []
        for option in request.options:
            mapping = {self.card_ids[id(card)]: CAPACITY + target.idx if attacks else self.card_ids[id(target)]
                       for card, target in option.declarations.items()}
            choices.append((mapping, option))
        for card in sorted({card for mapping, _ in choices for card in mapping}):
            self.cursor = card + 1
            targets = {mapping.get(card, -1) for mapping, _ in choices}
            menu = {(3 if target == -1 else (4 if attacks else 5), card, target) for target in targets}
            _, _, selected = self._next(menu)
            if selected != -1:
                self.drafted_declarations[card] = selected
            choices = [(mapping, option) for mapping, option in choices if mapping.get(card, -1) == selected]
        self.decision = self.cursor = 0
        return DecisionResult(choices[0][1])

    def _damage(self, request):
        self.decision = 3
        self.damage_source = self.card_ids[id(request.creature)] + 1
        self.remaining = request.amount
        def target_id(target):
            return CAPACITY + target.idx if isinstance(target, Player) else self.card_ids[id(target)]

        recipients = sorted(target_id(card) for card in request.recipients)
        choices = [({target_id(card): amount for card, amount in option.assignments.items()}, option)
                   for option in request.options]
        for card in recipients[:-1]:
            if not self.remaining:
                break
            self.cursor = card + 1
            menu = {(6, card, mapping.get(card, 0)) for mapping, _ in choices}
            _, _, amount = self._next(menu)
            self.drafted_damage[card] = amount
            self.remaining -= amount
            choices = [(mapping, option) for mapping, option in choices if mapping.get(card, 0) == amount]
        mapping, option = choices[0]
        self.drafted_damage.update(mapping)
        self.decision = self.cursor = self.damage_source = self.remaining = 0
        return DecisionResult(option)

    def _trigger_row(self, state, source, revision, definition, event, controller):
        key = definition.key
        subject, event_revision = -1, 0
        if key in DEFENDER_BINDINGS:
            subject = CAPACITY + event.payload["defender"].idx
        elif key == "loathing_damage":
            subject = CAPACITY + event.payload["target_object"].idx
        elif key == "battledriver_etb":
            subject = self.card_ids[id(event.source)]
            event_revision = (event.payload.get("object_revisions", {}).get(id(event.source), event.source.zone_revision)
                              + state.token_offsets.get(id(event.source), 0))
        ability = 8 + controller.idx if key == "thirst_death" else ABILITY_INDEX.get(key, 0)
        control = 0 if key == "thirst_death" else controller_override(source, controller)
        return (self.card_ids[id(source)], ability, subject,
                revision + state.token_offsets.get(id(source), 0), event_revision, control)

    def _trigger_order(self, request):
        if len(request.candidates) == 1:
            self.ordered_triggers = request.candidates
            return DecisionResult(TriggerOrderOption(request.candidates))
        self.decision = 8
        self.trigger_player = request.player.idx
        self.cast_resume_player = (request.player.idx + 1
                                   if any(trigger.event.key == "spell_cast" for trigger in request.candidates) else 0)
        self.drafted_triggers.clear()
        waiting = tuple(trigger for trigger in self.waiting_triggers
                        if trigger.controller is not request.player and request.player is request.state.active_player)
        entries = [(self._trigger_row(request.state, trigger.source, trigger.source_revision, trigger.definition,
                                      trigger.event, trigger.controller),
                    trigger) for trigger in (*request.candidates, *waiting)]
        entries.sort(key=lambda entry: entry[0])
        ordered = []
        for _ in range(len(request.candidates) - 1):
            self.pending_triggers = [row for row, _ in entries]
            menu = {(15, row[0], i) for i, (row, trigger) in enumerate(entries)
                    if trigger.controller is request.player and (i == 0 or row != self.pending_triggers[i - 1])}
            _, _, index = self._next(menu)
            row, trigger = entries.pop(index)
            if trigger.definition.key not in TARGETED_TRIGGERS or any(
                AbilityDecisionRequest(request.state, request.player, trigger).options
            ):
                self.drafted_triggers.append(row)
            ordered.append(trigger)
        self.decision = self.trigger_player = self.cast_resume_player = 0
        ordered.append(next(trigger for _, trigger in entries if trigger.controller is request.player))
        self.ordered_triggers = tuple(ordered)
        return DecisionResult(TriggerOrderOption(tuple(ordered)))

    def _trigger_target(self, request):
        state = request.state
        self.decision = 11
        self.trigger_player = request.player.idx
        self.cursor = len(state.stack.items) + 1
        source = self.card_ids[id(request.ability.source)]
        current = self.ordered_triggers.index(request.ability)
        self.drafted_triggers = [
            self._trigger_row(state, trigger.source, trigger.source_revision, trigger.definition, trigger.event, trigger.controller)
            for trigger in self.ordered_triggers[current:]
            if trigger is request.ability or any(AbilityDecisionRequest(state, request.player, trigger).options)
        ]
        self.pending_triggers = sorted(
            self._trigger_row(state, trigger.source, trigger.source_revision, trigger.definition, trigger.event, trigger.controller)
            for trigger in self.waiting_triggers
            if request.player is state.active_player and trigger.controller is not request.player
        )
        options = {
            (21, source, target_binding(option.action_generator.binding, self.card_ids)[0]): option
            for option in request.options
        }
        result = DecisionResult(options[self._next(options)])
        self.decision = self.trigger_player = self.cursor = 0
        return result

    def _discard(self, request):
        during_effect = isinstance(request, AbilityResolutionRequest)
        kind = 22 if during_effect and request.kind == "sacrifice" else 7
        self.decision = 12 if during_effect else 4
        if during_effect:
            self.resolving_card = self.card_ids[id(request.context.source)] + 1
            self.resolving_controller_override = controller_override(request.context.source, request.context.controller)
            self.program_counter = 2 if request.context.ability.is_spell else 0
            self.resolving_target = CAPACITY + request.player.idx + 1
        self.cursor = 0
        self.remaining = request.count
        self.drafted_discards.clear()
        choices = [(tuple(sorted(self.card_ids[id(card)] for card in option.cards)), option) for option in request.options]
        for i in range(request.count):
            menu = {(kind, ids[i], -1) for ids, _ in choices}
            _, card, _ = self._next(menu)
            self.drafted_discards.add(card)
            self.cursor = card + 1
            self.remaining -= 1
            choices = [(ids, option) for ids, option in choices if ids[i] == card]
        self.decision = self.cursor = self.remaining = 0
        self.resolving_card = self.program_counter = self.resolving_target = 0
        self.resolving_controller_override = 0
        return DecisionResult(choices[0][1])


def python_position(case, prefix, *, observe=None, zone_rules=()):
    menu_flags = 3 if case == "mana_actions" else int(case in ("mana_expiry", "caryatid_menu_one", "caryatid_menu_two"))
    controller = ScriptedController(prefix, menu_flags)
    if observe is not None:
        decide = controller._decide
        def capture(request):
            controller.request = request
            return decide(request)
        controller._decide = capture
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.rng = Random(11)
    state.replacement_rules.extend(zone_rules)
    full_turn = case in TURN_CASES
    state.turn.number = 1 if full_turn else 5
    state.skip_first_draw = full_turn
    if full_turn:
        state.players[0].last_turn_started = 1
    main_phase = case != "upkeep" and not full_turn
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN if main_phase else TurnPhase.UPKEEP
    cards = []

    def add(name, owner=0, zone=ZoneType.BATTLEFIELD):
        card = Card(CATALOG[name], state.players[owner])
        card.owner.add_card(card, zone)
        card.controlled_since = 0
        cards.append(card)
        return card

    if case in ("lethal_shock", "answered_shock", "full_roster", "mana_actions"):
        state.players[1].health = 2
        if case == "full_roster":
            for _ in range(60):
                add("Island", 1, ZoneType.DECK)
            for _ in range(58):
                add("Mountain", 0, ZoneType.DECK)
        add("Mountain")
        add("Shock", zone=ZoneType.HAND)
        if case == "answered_shock":
            add("Island", 1)
            add("Island", 1)
            add("Counterspell", 1, ZoneType.HAND)
        elif case == "mana_actions":
            add("Island", 1)
    elif case == "cast_guardian":
        add("Plains")
        add("Island")
        add("Sworn Guardian", zone=ZoneType.HAND)
        add("Island", 1)
        add("Island", 1)
        add("Counterspell", 1, ZoneType.HAND)
    elif case in ("cast_angel", "etb_guardian", "ability_chain", "ability_order"):
        for land in ("Plains", "Plains", "Forest", "Swamp", "Mountain"):
            add(land)
        add("Serra Angel" if case == "cast_angel" else "Spiritual Guardian", zone=ZoneType.HAND)
        if case == "etb_guardian":
            add("Island", 1)
            add("Island", 1)
            add("Counterspell", 1, ZoneType.HAND)
        elif case == "ability_chain":
            state.players[0].health = 24
            for name in ("Impassioned Orator", "Hallowed Priest", "Hallowed Priest",
                         "Angel of Vitality", "Angel of Vitality"):
                add(name)
        elif case == "ability_order":
            add("Impassioned Orator")
            add("Impassioned Orator")
    elif case == "activated_delver":
        add("Jungle Delver").state.counters[CounterType.PLUS_ONE] = 1
        for name in ("Forest", "Plains", "Plains", "Plains"):
            add(name)
        add("Mountain", 1)
        add("Shock", 1, ZoneType.HAND)
    elif case == "vitality_threshold":
        state.players[1].health = 26
        add("Angel of Vitality", 1).state.damage_marked = 2
        add("Mountain")
        add("Shock", zone=ZoneType.HAND)
    elif case == "unsummon_aura":
        creature = add("Sworn Guardian", 1)
        creature.is_tapped = True
        creature.state.counters[CounterType.PLUS_ONE] = 1
        creature.state.damage_marked = 1
        add("Pacifism").attach(creature, state)
        add("Island")
        add("Unsummon", zone=ZoneType.HAND)
    elif case in ("murder_response", "cut_response"):
        for _ in range(3 if case == "murder_response" else 2):
            add("Swamp")
        add("Murder" if case == "murder_response" else "Cruel Cut", zone=ZoneType.HAND)
        add("Fencing Ace")
        creature = add("Sworn Guardian", 1)
        creature.is_tapped = True
        creature.state.counters[CounterType.PLUS_ONE] = 1
        add("Forest", 1)
        add("Stony Strength", 1, ZoneType.HAND)
        add("Sentinel Spider", 1)
    elif case == "uncounterable_blaze":
        for _ in range(6):
            add("Mountain")
        add("Inescapable Blaze", zone=ZoneType.HAND)
        add("Serra Angel", 1)
        add("Island", 1)
        add("Island", 1)
        add("Counterspell", 1, ZoneType.HAND)
    elif case == "vampire_activation":
        for _ in range(7):
            add("Swamp")
        add("Vampire Opportunist")
        add("Hallowed Priest")
        add("Angel of Vitality")
        add("Island", 1)
        add("Unsummon", 1, ZoneType.HAND)
    elif case == "token_leader":
        for _ in range(4):
            add("Mountain")
        add("Goblin Gang Leader", zone=ZoneType.HAND)
        add("Impassioned Orator")
    elif case in ("token_gathering", "token_reuse"):
        for _ in range(6 if case == "token_reuse" else 3):
            add("Mountain")
        add("Goblin Gathering", zone=ZoneType.HAND)
        if case == "token_gathering":
            add("Goblin Gathering", zone=ZoneType.GRAVEYARD)
        else:
            add("Goblin Gathering", zone=ZoneType.HAND)
            add("Mountain", 1)
            add("Shock", 1, ZoneType.HAND)
    elif case == "burn_bright":
        for _ in range(3):
            add("Mountain")
        add("Burn Bright", zone=ZoneType.HAND)
        add("Nest Robber")
        add("Angel of Vitality")
        add("Sworn Guardian", 1)
        state.players[0].health = 26
    elif case == "skeleton_recursion":
        for _ in range(6):
            add("Swamp")
        add("Sanitarium Skeleton", zone=ZoneType.GRAVEYARD)
    elif case in ("archer_trigger", "rakshasa_trigger", "sphinx_trigger", "sphinx_no_target", "indrik_trigger"):
        name, land, count = {
            "archer_trigger": ("Skeleton Archer", "Swamp", 4),
            "rakshasa_trigger": ("Soulhunter Rakshasa", "Swamp", 5),
            "sphinx_trigger": ("Riddlemaster Sphinx", "Island", 6),
            "sphinx_no_target": ("Riddlemaster Sphinx", "Island", 6),
            "indrik_trigger": ("Affectionate Indrik", "Forest", 6),
        }[case]
        for _ in range(count):
            add(land)
        add(name, zone=ZoneType.HAND)
        if case != "sphinx_no_target":
            add("Typhoid Rats", 1)
        if case == "archer_trigger":
            add("Charmed Stray")
        if case in ("sphinx_trigger", "indrik_trigger"):
            add("Island", 1)
            add("Unsummon", 1, ZoneType.HAND)
    elif case == "goblin_lord":
        add("Goblin Trashmaster")
        add("Goblin Tunneler").state.damage_marked = 1
        add("Goblin Gang Leader", 1)
        for _ in range(3):
            add("Swamp", 1)
        add("Murder", 1, ZoneType.HAND)
    elif case in ("eternal_thirst", "eternal_thirst_batch", "eternal_thirst_token"):
        host = None if case == "eternal_thirst_token" else add("Typhoid Rats")
        thirst = add("Eternal Thirst")
        if host is not None:
            thirst.attach(host, state)
        add("Nest Robber", 1)
        if case == "eternal_thirst":
            add("Mountain")
            add("Shock", zone=ZoneType.HAND)
        else:
            if host is not None:
                add("Eternal Thirst").attach(host, state)
            for name in ("Island", "Plains", "Plains", "Mountain"):
                add(name)
            add("Supreme Verdict", zone=ZoneType.HAND)
    elif case == "sengir_history":
        add("Sengir Vampire")
        add("Frilled Sea Serpent", 1)
        add("Forest")
        add("Plains")
        add("Mountain")
        add("Rabid Bite", zone=ZoneType.HAND)
        add("Shock", zone=ZoneType.HAND)
    elif case == "siege_enters":
        for _ in range(7):
            add("Mountain")
        add("Siege Dragon", zone=ZoneType.HAND)
        add("Wall of Runes")
        add("Wall of Runes", 1)
        add("Sworn Guardian", 1)
    elif case == "battledriver_departed":
        add("Ogre Battledriver")
        add("Island")
        add("Plains")
        add("Sworn Guardian", zone=ZoneType.HAND)
        add("Island", 1)
        add("Unsummon", 1, ZoneType.HAND)
    elif case == "tunneler_target":
        add("Goblin Tunneler")
        add("Nest Robber")
        add("Sentinel Spider", 1)
        add("Island", 1)
        add("Unsummon", 1, ZoneType.HAND)
    elif case == "serpent_unblockable":
        add("Frilled Sea Serpent")
        for _ in range(7):
            add("Island")
    elif case in ("glint_response", "unlikely_aid"):
        add("Hallowed Priest")
        add("Plains")
        add("Island" if case == "glint_response" else "Swamp")
        add("Glint" if case == "glint_response" else "Unlikely Aid", zone=ZoneType.HAND)
        for _ in range(1 if case == "glint_response" else 3):
            add("Mountain" if case == "glint_response" else "Swamp", 1)
        add("Shock" if case == "glint_response" else "Murder", 1, ZoneType.HAND)
    elif case == "compound_fracture":
        add("Swamp")
        add("Compound Fracture", zone=ZoneType.HAND)
        add("Compound Fracture", zone=ZoneType.GRAVEYARD)
        add("Sworn Guardian", 1)
        add("Nest Robber", 1)
    elif case == "reward_aura":
        for _ in range(5):
            add("Plains")
        add("Hallowed Priest")
        add("Angelic Reward", zone=ZoneType.HAND)
        add("Mountain", 1)
        add("Shock", 1, ZoneType.HAND)
    elif case in ("stray_counters", "packhunter_counters"):
        stray = case == "stray_counters"
        name = "Charmed Stray" if stray else "Baloth Packhunter"
        for _ in range(1 if stray else 4):
            add("Plains" if stray else "Forest")
        add(name, zone=ZoneType.HAND)
        add(name)
        add(name, 1)
        add("Sworn Guardian")
    elif case in ("supreme_verdict", "verdict_missing_blue"):
        add("Plains")
        add("Plains")
        add("Plains")
        add("Island" if case == "supreme_verdict" else "Plains")
        add("Supreme Verdict", zone=ZoneType.HAND)
        add("Hallowed Priest")
        add("Sworn Guardian", 1)
        add("Island", 1)
        add("Island", 1)
        add("Counterspell", 1, ZoneType.HAND)
    elif case == "mystic_payment":
        add("Woodland Mystic")
        add("Jungle Delver", zone=ZoneType.HAND)
    elif case in ("caryatid_menu_one", "caryatid_menu_two", "caryatid_bundle", "caryatid_multicolor"):
        add("Ilysian Caryatid")
        if case != "caryatid_menu_one":
            add("Serra Angel")
        if case == "caryatid_bundle":
            add("Stony Strength", zone=ZoneType.HAND)
        elif case == "caryatid_multicolor":
            add("Ilysian Caryatid")
            add("Supreme Verdict", zone=ZoneType.HAND)
            add("Hallowed Priest", 1)
    elif case in ("nightmare_swamps", "nightmare_zero"):
        for _ in range(6 if case == "nightmare_swamps" else 4):
            add("Swamp" if case == "nightmare_swamps" else "Plains")
        if case == "nightmare_zero":
            add("Ilysian Caryatid")
            add("Serra Angel")
        add("Nightmare", zone=ZoneType.HAND)
    elif case == "shaman_flying":
        for name in ("Plains", "Plains", "Island", "Mountain", "Mountain"):
            add(name)
        add("Waterkin Shaman")
        add("Serra Angel", zone=ZoneType.HAND)
        add("Nest Robber", zone=ZoneType.HAND)
    elif case == "phoenix_death":
        add("Immortal Phoenix")
        for _ in range(3):
            add("Swamp", 1)
        add("Murder", 1, ZoneType.HAND)
    elif case == "cullblade_batch":
        for land in ("Plains", "Plains", "Island", "Swamp", "Swamp", "Mountain"):
            add(land)
        add("Supreme Verdict", zone=ZoneType.HAND)
        add("Unlikely Aid", zone=ZoneType.HAND)
        add("Malakir Cullblade")
        add("Malakir Cullblade", 1)
        add("Immortal Phoenix", 1)
    elif case == "djinn_cast":
        add("Soulblade Djinn", 1)
        add("Soulblade Djinn", 1)
        add("Mountain", 1)
        add("Shock", 1, ZoneType.HAND)
    elif case in ("aura_damage", "aura_fizzles"):
        guardian = add("Sworn Guardian", 1)
        add("Mountain")
        add("Shock", zone=ZoneType.HAND)
        if case == "aura_damage":
            add("Pacifism").attach(guardian, state)
            add("Mountain")
            add("Shock", zone=ZoneType.HAND)
        else:
            add("Plains")
            add("Plains")
            guardian.state.damage_marked = 2
            add("Pacifism", zone=ZoneType.HAND)
    elif full_turn:
        add("Mountain")
        add("Island", 1).is_tapped = True
        if case == "turn_cycle":
            for name in ("Shock", "Mountain", "Plains"):
                add(name, zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
            add("Forest", 1, ZoneType.DECK)
            state.players[0].mana_pool.add_pair(ManaType.RED, 1)
        elif case == "mana_expiry":
            pass
        elif case in ("opt_scry", "opt_empty"):
            add("Island")
            add("Opt", zone=ZoneType.HAND)
            if case == "opt_scry":
                for name in ("Shock", "Island", "Plains"):
                    add(name, zone=ZoneType.DECK)
                add("Forest", 1, ZoneType.DECK)
        elif case in ("cloudkin_draw", "visionary_draw"):
            if case == "cloudkin_draw":
                add("Island")
                add("Island")
                name = "Cloudkin Seer"
            else:
                add("Forest")
                add("Forest")
                name = "Elvish Visionary"
            add(name, zone=ZoneType.HAND)
            add("Fencing Ace", zone=ZoneType.DECK)
            add("Island", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case == "winged_discount":
            add("Island")
            add("Serra Angel")
            add("Winged Words", zone=ZoneType.HAND)
            add("Island", zone=ZoneType.DECK)
            add("Plains", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case == "overflow_target":
            for _ in range(6):
                add("Island")
            add("Overflowing Insight", zone=ZoneType.HAND)
            for _ in range(7):
                add("Island", zone=ZoneType.DECK)
            for _ in range(3):
                add("Island", 1, ZoneType.DECK)
        elif case == "wall_scry":
            add("Island")
            add("Wall of Runes", zone=ZoneType.HAND)
            add("Island", zone=ZoneType.DECK)
            add("Plains", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case == "storm_scry":
            add("Storm Strike", zone=ZoneType.HAND)
            add("Nest Robber")
            add("Plains", zone=ZoneType.DECK)
            add("Mountain", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case == "waterknot_untap":
            add("Island")
            add("Island")
            add("Waterknot", zone=ZoneType.HAND)
            add("Sworn Guardian", 1)
            add("Island", 1, ZoneType.DECK)
        elif case == "tactical_block":
            add("Plains")
            add("Tactical Advantage", zone=ZoneType.HAND)
            add("Hallowed Priest")
            add("Nest Robber", 1)
        elif case == "epic_trample":
            for _ in range(5):
                add("Forest")
            add("Epic Proportions", zone=ZoneType.HAND)
            add("Hallowed Priest")
            add("Sworn Guardian", 1)
        elif case == "ceratops_double_strike":
            add("Goring Ceratops")
            add("Nest Robber")
            add("Sworn Guardian", 1)
        elif case == "bond_lifelink":
            for _ in range(4):
                add("Plains")
            add("Bond of Discipline", zone=ZoneType.HAND)
            add("Hallowed Priest")
            add("Nest Robber")
            add("Sworn Guardian", 1)
        elif case == "warden_discount":
            add("Plains")
            add("Plains")
            add("Island")
            add("Warden of Evos Isle")
            add("Serra Angel", zone=ZoneType.HAND)
        elif case == "drake_flying":
            add("Windstorm Drake")
            receiver = add("Sworn Guardian")
            add("Angelic Reward").attach(receiver, state)
            add("Serra Angel", 1)
        elif case == "brontodon_attack":
            add("Forest")
            add("Rampaging Brontodon")
        elif case == "sleep_untap":
            for _ in range(3):
                add("Island")
            add("Sleep", zone=ZoneType.HAND)
            add("Sworn Guardian", 1)
            for owner in range(2):
                for _ in range(2):
                    add("Island", owner, ZoneType.DECK)
        elif case == "unicorn_blocks":
            add("Prized Unicorn")
            add("Fencing Ace")
            add("Nest Robber", 1)
            add("Sworn Guardian", 1)
        elif case == "tunneler_sickness":
            add("Goblin Tunneler").controlled_since = 1
            add("Sworn Guardian")
            add("Island", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case in ("majesty_draw", "majesty_lost_power"):
            add("Colossal Majesty", 1)
            add("Serra Angel", 1)
            add("Island", 1, ZoneType.DECK)
            add("Plains", 1, ZoneType.DECK)
            if case == "majesty_lost_power":
                add("Island")
                add("Unsummon", zone=ZoneType.HAND)
        elif case == "commander_draw":
            add("Plains")
            add("Inspiring Commander")
            add("Fencing Ace", zone=ZoneType.HAND)
            add("Island", zone=ZoneType.DECK)
            add("Plains", zone=ZoneType.DECK)
        elif case in ("gorger_life_loss", "gorger_quiet"):
            add("Savage Gorger")
            if case == "gorger_life_loss":
                add("Shock", zone=ZoneType.HAND)
        elif case == "guardian_declared_group":
            add("Angelic Guardian")
            add("Leonin Warleader")
        elif case in ("octoprophet_scry", "octoprophet_short_scry"):
            for _ in range(3):
                add("Island")
            add("Octoprophet", zone=ZoneType.HAND)
            add("Plains", zone=ZoneType.DECK)
            if case == "octoprophet_scry":
                add("Swamp", zone=ZoneType.DECK)
                add("Forest", zone=ZoneType.DECK)
            add("Island", 1, ZoneType.DECK)
        elif case == "rabid_bite":
            add("Forest")
            add("Plains")
            add("Rabid Bite", zone=ZoneType.HAND)
            add("Charmed Stray")
            add("Typhoid Rats")
            add("Sworn Guardian", 1)
            add("Nest Robber", 1)
            add("Island", 1)
            add("Unsummon", 1, ZoneType.HAND)
        elif case in ("mardu_discard", "mardu_empty_cost"):
            for _ in range(3):
                add("Swamp")
            add("Mardu Outrider", zone=ZoneType.HAND)
            if case == "mardu_discard":
                add("Volcanic Dragon", zone=ZoneType.HAND)
                add("Sworn Guardian", zone=ZoneType.HAND)
        elif case == "windreader_optional":
            add("Serra Angel")
            add("Nest Robber")
            add("Windreader Sphinx", 1)
            add("Swamp", 1, ZoneType.DECK)
            add("Plains", 1, ZoneType.DECK)
        elif case == "world_shaper":
            add("World Shaper")
            add("Forest", zone=ZoneType.DECK)
            add("Mountain", zone=ZoneType.DECK)
            add("Nest Robber", zone=ZoneType.DECK)
            add("Plains", zone=ZoneType.GRAVEYARD)
            for _ in range(3):
                add("Swamp", 1)
            add("Murder", 1, ZoneType.HAND)
            add("Plains", 1, ZoneType.DECK)
        elif case in ("bad_deal", "bad_deal_short", "bad_deal_failed_draw"):
            for _ in range(5):
                add("Swamp")
            add("Bad Deal", zone=ZoneType.HAND)
            if case != "bad_deal_failed_draw":
                for name in ("Forest", "Swamp", "Plains"):
                    add(name, zone=ZoneType.DECK)
            add("Forest", 1, ZoneType.HAND)
            if case == "bad_deal":
                add("Serra Angel", 1, ZoneType.HAND)
                add("Plains", 1, ZoneType.HAND)
            add("Swamp", 1, ZoneType.DECK)
        elif case == "demon_sacrifice":
            add("Demon of Loathing")
            add("Sworn Guardian", 1)
            add("Nest Robber", 1)
            add("Plains", zone=ZoneType.DECK)
            add("Swamp", 1, ZoneType.DECK)
        elif case == "sengir_combat":
            add("Sengir Vampire")
            add("Sentinel Spider", 1)
            add("Swamp", zone=ZoneType.DECK)
            add("Plains", 1, ZoneType.DECK)
        elif case == "discard_boundary":
            for _ in range(9):
                add("Mountain", zone=ZoneType.HAND)
        elif case in ("combat_flying", "combat_split"):
            add("Serra Angel")
            add("Sentinel Spider", 1)
            add("Sentinel Spider" if case == "combat_split" else "Sworn Guardian", 1)
            if case == "combat_split":
                add("Sentinel Spider", 1)
        elif case == "combat_restrictions":
            state.players[1].health = 2
            pacified = add("Sworn Guardian")
            add("Pacifism", 1).attach(pacified, state)
            add("Sworn Guardian").controlled_since = 1
            add("Serra Angel").is_tapped = True
            add("Nest Robber").controlled_since = 1
            add("Sworn Guardian", 1).is_tapped = True
        elif case == "combat_double_strike":
            state.players[1].health = 2
            add("Fencing Ace")
        elif case == "combat_first_hit":
            add("Fencing Ace")
            add("Typhoid Rats", 1)
        elif case == "combat_deathtouch":
            add("Typhoid Rats")
            add("Sentinel Spider", 1)
        elif case == "combat_ravager":
            add("Molten Ravager")
        elif case == "cadet_blocked":
            add("Tin Street Cadet")
            add("Sworn Guardian", 1)
            add("Sworn Guardian", 1)
        elif case == "confront_tokens":
            add("Serra Angel")
            for _ in range(4):
                add("Plains", 1)
            add("Confront the Assault", 1, ZoneType.HAND)
            add("Island", 1, ZoneType.DECK)
        elif case in ("warleader_lifelink", "warleader_lki"):
            add("Leonin Warleader")
            add("Hallowed Priest")
            add("Angel of Vitality")
            if case == "warleader_lki":
                add("Sworn Guardian", 1)
        elif case in ("siege_attack", "siege_lifelink", "siege_wall", "siege_wall_response"):
            dragon = add("Siege Dragon")
            add("Nest Robber", 1)
            add("Spiritual Guardian", 1)
            add("Angel of Vitality", 1)
            if case == "siege_lifelink":
                add("Eternal Thirst").attach(dragon, state)
            if case in ("siege_wall", "siege_wall_response"):
                add("Wall of Runes", 1)
            if case == "siege_wall_response":
                add("Swamp")
                add("Swamp")
                add("Murder", zone=ZoneType.HAND)
        elif case == "raid_attacks":
            add("Mountain")
            add("Plains")
            add("Raid Bombardment", zone=ZoneType.HAND)
            add("Fencing Ace")
            add("Nest Robber")
            add("Sentinel Spider")
        elif case == "battledriver_entry":
            add("Island")
            add("Ogre Battledriver")
            add("Sworn Guardian", zone=ZoneType.HAND)
        elif case in ("moorland_first_strike", "moorland_late_first_strike"):
            add("Plains")
            add("Plains")
            add("Moorland Inquisitor")
            add("Nest Robber", 1)
            if case == "moorland_late_first_strike":
                add("Fencing Ace")
        elif case in ("combat_trample", "combat_trample_unblocked"):
            add("Wildwood Patrol")
            add("Sworn Guardian" if case == "combat_trample" else "Nest Robber", 1)
            if case == "combat_trample_unblocked":
                add("Shock", zone=ZoneType.HAND)
        elif case == "combat_controlled":
            add("Nest Robber", 1).set_controller(state.players[0])
            add("Sworn Guardian").set_controller(state.players[1])
        else:
            add("Nest Robber")
            blocker = add("Sworn Guardian", 1)
            if case == "combat_block_removed":
                blocker.state.damage_marked = 1
                add("Shock", zone=ZoneType.HAND)
            elif case == "combat_attacker_removed":
                add("Mountain", 1)
                add("Shock", 1, ZoneType.HAND)
    else:
        add("Plains")
        add("Plains", zone=ZoneType.HAND)
        add("Swamp", zone=ZoneType.HAND)
        add("Serra Angel", zone=ZoneType.HAND)
    if case != "full_roster" and not full_turn:
        for owner in range(2):
            for _ in range(3):
                add("Island", owner, ZoneType.DECK)
    state.roster = len(cards)
    state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
    if case == "eternal_thirst_token":
        host = Card(RED_GOBLIN, state.players[0], is_token=True)
        host.owner.add_card(host, ZoneType.BATTLEFIELD)
        thirst.attach(host, state)
    processor = ActionProcessor(ReferenceResolutionEngine(controller))
    try:
        if full_turn:
            GameLoop(None, processor).run(state)
        else:
            PriorityWindow(state, PriorityWindowContext(main_phase), processor).run()
    except DecisionReached as pause:
        if observe is not None:
            observe(controller.request, pause.actions)
        actions = set(pause.actions)
        stop = pause.stop
    else:
        actions = set()
        stop = 2 if state.is_game_over else 1
    assert controller.consumed == len(prefix), prefix
    return project_position(state, cards, controller, full_turn, menu_flags, stop), actions


def project_position(state, cards, controller, full_turn, menu_flags, stop=0):
    image = PositionImage()
    image.active = state.active_player.idx
    image.priority = state.priority.current_player.idx
    image.passes = sum(1 << player.idx for player in state.priority.passed_players)
    image.closed = stop
    image.main_phase = state.turn.phase in {TurnPhase.PRECOMBAT_MAIN, TurnPhase.POSTCOMBAT_MAIN}
    image.phase = state.turn.phase.value if full_turn else 0
    image.turn = state.turn.number if full_turn else 0
    image.skip_first_draw = full_turn and state.skip_first_draw
    image.lost_players = sum(1 << p.idx for p in state.players if not p.is_alive)
    if not stop:
        image.failed_draw_players = sum(1 << p.idx for p in state.players if p.failed_draw)
    image.menu_flags = menu_flags
    image.trigger_player = controller.trigger_player
    image.cast_resume_player = controller.cast_resume_player
    if any(card.name == "Savage Gorger" for card in cards):
        image.life_lost_this_turn = sum(1 << player.idx for player in state.players if lost_life_this_turn(state, player))
    image.resolving_card = controller.resolving_card
    image.program_counter = controller.program_counter
    image.resolving_target = controller.resolving_target
    image.resolving_source_revision = controller.resolving_source_revision
    image.resolving_target_revision = controller.resolving_target_revision
    image.resolving_controller_override = controller.resolving_controller_override
    image.decision = controller.decision
    image.decision_card = controller.cursor
    image.damage_source = controller.damage_source
    image.decision_remaining = controller.remaining
    state.combat.prune()
    image.had_attackers = state.combat.had_attackers
    attackers = {controller.card_ids[id(card)] for card in state.combat.attackers}
    blockers = {controller.card_ids[id(card)]: controller.card_ids[id(target)] for card, target in state.combat.blockers.items()}
    declared_attackers = ({controller.card_ids[id(event.source)] for event in state.turn_events if event.key == "attacker_declared"}
                          if any(card.name == "Angelic Guardian" for card in cards) else set())
    if image.decision == 1:
        attackers.update(controller.drafted_declarations)
    elif image.decision == 2:
        blockers.update(controller.drafted_declarations)
    links = {}
    for player in state.players:
        image.life[player.idx] = player.health
        image.lands_played[player.idx] = player.lands_played_this_turn
        for color, kind in enumerate(COLORS):
            image.mana[color][player.idx] = player.mana_pool.get(kind, 0)
        top = -1
        if full_turn:
            for card in player.deck.values():
                card_id = controller.card_ids[id(card)]
                links[card_id] = top
                top = card_id
        image.library_top[player.idx] = top
    image.card_count = state.roster + len(state.token_slots)
    battlefield = [card for card in cards + state.token_slots if card.zone == ZoneType.BATTLEFIELD]
    controllers = {id(card): card.get_controller(state) for card in battlefield}
    attachments = {id(card.attached_to): [] for card in cards if card.attached_to is not None}
    for card in cards:
        if card.attached_to is not None and card.name in AURA_MODIFIERS:
            attachments[id(card.attached_to)].append(AURA_MODIFIERS[card.name])
    for index, card in enumerate(cards + state.token_slots):
        if card.is_token and card._game_state is not state:
            image.cards[index].revision = state.token_revision(card)
            continue
        attached = controller.card_ids[id(card.attached_to)] if card.attached_to is not None else -1
        creature = card.zone is ZoneType.BATTLEFIELD and CardType.CREATURE in card.definition.types
        plus_counters = card.state.counters.get(CounterType.PLUS_ONE, 0)
        current_controller = controllers.get(id(card), card.owner)
        vitality_bonus = 2 if creature and card.name == "Angel of Vitality" and current_controller.health >= 25 else 0
        modifiers = attachments.get(id(card), ())
        aura_bonus = sum(bonus for bonus, _ in modifiers)
        aura_keywords = frozenset().union(*(keywords for _, keywords in modifiers))
        normal_bonus = plus_counters + vitality_bonus + aura_bonus
        if creature and card.name in GOBLINS:
            normal_bonus += sum(other.name == "Goblin Trashmaster" and other is not card
                                and controllers[id(other)] is current_controller for other in battlefield)
        effective_keywords = card.get_stat(STAT_KEYWORDS, state) if creature else frozenset()
        if creature and card.name == "Nightmare":
            normal_bonus += sum(other.name == "Swamp" and controllers[id(other)] is current_controller for other in battlefield)
        drake_bonus = (sum(other.name == "Windstorm Drake" and other is not card
                           and controllers[id(other)] is current_controller for other in battlefield)
                       if "flying" in effective_keywords else 0)
        temporary_power = card.get_power(state) - card.definition.power - normal_bonus - drake_bonus if creature else 0
        temporary_toughness = card.get_toughness(state) - card.definition.toughness - normal_bonus if creature else 0
        temporary_keywords = 0
        for name in effective_keywords - card.definition.keywords - aura_keywords:
            temporary_keywords |= KEYWORDS.get(name, 0)
        early_damage = False
        if index in attackers or index in blockers:
            if state.combat._first_strike_step:
                early_damage = card not in state.combat._normal_damage_creatures
            elif state.turn.phase is TurnPhase.FIRST_COMBAT_DAMAGE:
                early_damage = bool(effective_keywords & {"first strike", "double strike"})
        image.cards[index] = CardRow(KIND[card.name], card.owner.idx, ZONE[card.zone],
                                    card.is_tapped, state.token_revision(card), card.state.damage_marked,
                                    attached, links.get(index, -1),
                                    max(0, card.controlled_since) if full_turn and card.zone is ZoneType.BATTLEFIELD else 0,
                                    (1 + 2 * (card in state.combat.blocked) + 4 * (index in declared_attackers))
                                    if index in attackers else 0,
                                    blockers.get(index, -1) + 1,
                                    controller.drafted_damage.get(index, 0) if image.decision == 3 else 0,
                                    int(image.decision in (4, 12) and index in controller.drafted_discards),
                                    plus_counters, temporary_power, temporary_keywords, early_damage, temporary_toughness,
                                    int(creature and card.state.skip_untap is not None), int(current_controller is not card.owner))
    for event in state.turn_events:
        source, target = event.source, event.payload.get("target_object")
        if (event.key == "damage_dealt" and source in battlefield and source.name == "Sengir Vampire"
                and target in battlefield and event.payload.get("amount", 0) > 0
                and event.payload.get("source_revision") == source.zone_revision
                and event.payload.get("target_revision") == target.zone_revision):
            slot = controller.card_ids[id(target)]
            image.damage_history[controller.card_ids[id(source)]][slot // 32] |= 1 << (slot % 32)
    image.stack_size = len(state.stack.items)
    for index, item in enumerate(state.stack.items):
        context = item.action_resolution.context
        second, second_revision = -1, 0
        if context.source.name == "Rabid Bite":
            target, revision = target_binding(context.targets, controller.card_ids, state.token_offsets, slot="own")
            second, second_revision = target_binding(context.targets, controller.card_ids, state.token_offsets, slot="other")
        else:
            target, revision = target_binding(context.targets, controller.card_ids, state.token_offsets)
        kind = 0 if context.ability.is_spell else 1 if isinstance(context.ability, TriggerAbilityDefinition) else 2
        source = controller.card_ids[id(context.source)]
        ability, subject, event_revision = 0, 0, 0
        source_revision = context.source_revision if kind else 0
        control = controller_override(context.source, context.controller)
        if kind == 1:
            _, ability, subject, source_revision, event_revision, control = controller._trigger_row(
                state, context.source, context.source_revision, context.ability, context.trigger_event, context.controller)
        image.stack[index] = StackRow(source, target, revision, kind, ability, subject, event_revision,
                                      source_revision, second + 1, second_revision, control)
    if image.decision in (8, 11):
        for card_id, ability, subject, revision, event_revision, control in controller.drafted_triggers:
            image.stack[image.stack_size] = StackRow(card_id, -1, 0, 1, ability, subject, event_revision, revision, 0, 0, control)
            image.stack_size += 1
        image.pending_size = len(controller.pending_triggers)
        for index, row in enumerate(controller.pending_triggers):
            image.pending[index] = TriggerRow(*row)
    return image


def compare(dll, position, case, root):
    native = PositionImage()
    edges = 0
    exercised = False

    def visit(prefix):
        nonlocal edges, exercised
        reference, expected = python_position(case, prefix) if prefix else root
        dll.image(position, c.byref(native))
        if bytes(reference) != bytes(native):
            words = (c.c_int32 * (c.sizeof(native) // c.sizeof(c.c_int32)))
            differences = [(i, a, b) for i, (a, b) in enumerate(zip(
                words.from_buffer_copy(reference), words.from_buffer_copy(native))) if a != b]
            raise AssertionError(f"Position mismatch at {prefix}: (word, Python, C++) {differences}")
        key = dll.hash(position)
        assert key == dll.recompute_hash(position), prefix
        if case in ("warleader_lifelink", "warleader_lki"):
            priest_id, priest = next((i, row) for i, row in enumerate(native.cards[:native.card_count])
                                    if row.kind == KIND["Hallowed Priest"])
            if case == "warleader_lifelink":
                exercised |= native.life[0] == 24 and priest.plus_counters == 2
            else:
                pending = [row for row in native.pending[:native.pending_size] if row.card == priest_id]
                exercised |= (native.life[0] == 24 and priest.zone == ZONE[ZoneType.GRAVEYARD] and len(pending) == 2
                              and all(row.source_revision < priest.revision for row in pending))
        elif case == "siege_lifelink":
            exercised |= native.life[0] == 24
        elif case == "token_reuse":
            exercised |= any(row.kind == KIND["Goblin"] and row.revision == 3 for row in native.cards[:native.card_count])
        elif case in ("moorland_first_strike", "moorland_late_first_strike"):
            inquisitor, = (row for row in native.cards[:native.card_count] if row.kind == KIND["Moorland Inquisitor"])
            robber, = (row for row in native.cards[:native.card_count] if row.kind == KIND["Nest Robber"])
            expected_zone = ZoneType.BATTLEFIELD if case == "moorland_first_strike" else ZoneType.GRAVEYARD
            exercised |= robber.zone == ZONE[ZoneType.GRAVEYARD] and inquisitor.zone == ZONE[expected_zone]
        if native.decision or native.stack_size or native.card_count != root[0].card_count:
            restored = dll.create(c.byref(native))
            assert restored, ("position failed to import", case, prefix)
            try:
                assert dll.hash(restored) == key
            finally:
                dll.destroy(restored)
        count = dll.actions(position, None, 0)
        actions = (Action * count)()
        assert dll.actions(position, actions, len(actions)) == count
        assert expected == {action.key() for action in actions}, (prefix, expected, list(a.key() for a in actions))
        mark = dll.mark(position)
        before = bytes(native)
        selected = actions
        if (case in TURN_CASES or case == "token_reuse") and actions:
            if (case in ("combat_split", "combat_trample") and native.decision == 3) or native.decision in (9, 10, 12):
                selected = actions
            else:
                def preferred(action):
                    if case == "turn_cycle":
                        return action.kind == 2
                    if case == "mana_expiry":
                        return action.kind == 12 and native.phase == TurnPhase.UPKEEP.value
                    if case == "combat_ravager":
                        return action.kind == 4 or (action.kind == 14 and native.phase == TurnPhase.BEGIN_COMBAT.value)
                    if case in ("opt_scry", "opt_empty"):
                        return action.kind == 1 and native.cards[action.card].kind == KIND["Opt"]
                    if case in ("cloudkin_draw", "visionary_draw"):
                        name = "Cloudkin Seer" if case == "cloudkin_draw" else "Elvish Visionary"
                        return action.kind == 1 and native.cards[action.card].kind == KIND[name]
                    if case == "winged_discount":
                        return action.kind == 1 and native.cards[action.card].kind == KIND["Winged Words"]
                    if case == "overflow_target":
                        return action.kind == 1 and action.target == CAPACITY + 1
                    if case == "wall_scry":
                        return action.kind == 1 and native.cards[action.card].kind == KIND["Wall of Runes"]
                    if case in ("tactical_block", "storm_scry", "waterknot_untap", "epic_trample") and action.kind == 1:
                        return action.target < native.card_count and native.cards[action.target].owner == int(case == "waterknot_untap")
                    if case in ("bond_lifelink", "warden_discount") and action.kind == 1:
                        return native.cards[action.card].kind == KIND["Bond of Discipline" if case == "bond_lifelink" else "Serra Angel"]
                    if case == "sleep_untap":
                        return action.kind == 1 and action.target == CAPACITY + 1
                    if case == "majesty_lost_power":
                        return action.kind == 1 and native.phase == TurnPhase.UPKEEP.value and native.active == 1 and native.stack_size
                    if case == "commander_draw" and action.kind == 1:
                        return native.cards[action.card].kind == KIND["Fencing Ace"]
                    if case in ("octoprophet_scry", "octoprophet_short_scry") and action.kind == 1:
                        return native.cards[action.card].kind == KIND["Octoprophet"]
                    if case == "rabid_bite" and action.kind == 1:
                        return native.cards[action.card].kind in (KIND["Rabid Bite"], KIND["Unsummon"])
                    if case == "mardu_discard" and action.kind == 1:
                        return native.cards[action.card].kind == KIND["Mardu Outrider"]
                    if case in ("bad_deal", "bad_deal_short", "bad_deal_failed_draw"):
                        return action.kind == 1 and native.cards[action.card].kind == KIND["Bad Deal"]
                    if case in ("demon_sacrifice", "sengir_combat"):
                        return action.kind in (4, 5)
                    if case in ("windreader_optional", "world_shaper"):
                        if action.kind == 1 and case == "world_shaper":
                            return any(previous[0] in (19, 20) for previous in prefix)
                        return action.kind == 4
                    if case in ("gorger_life_loss", "gorger_quiet"):
                        return case == "gorger_life_loss" and action.kind == 1 and action.target == CAPACITY + 1
                    if case == "guardian_declared_group" and action.kind == 15:
                        return native.cards[action.card].kind == KIND["Angelic Guardian"]
                    if case in ("raid_attacks", "battledriver_entry") and action.kind == 1:
                        return native.cards[action.card].kind in (KIND["Raid Bombardment"], KIND["Sworn Guardian"])
                    if case == "siege_wall_response" and action.kind == 1 and native.stack_size:
                        return (native.cards[action.target].kind == KIND["Wall of Runes"]
                                and native.stack[native.stack_size - 1].ability == 1)
                    if case == "token_reuse":
                        if action.kind != 1:
                            return False
                        if native.cards[action.card].kind == KIND["Shock"]:
                            return 0 <= action.target < native.card_count and native.cards[action.target].kind == KIND["Goblin"]
                        return action.card == 6 or any(row.kind == 0 for row in native.cards[:native.card_count])
                    if case == "confront_tokens" and action.kind == 1:
                        return native.cards[action.card].kind == KIND["Confront the Assault"]
                    if case == "warleader_lki" and action.kind == 5:
                        return native.cards[action.target].kind == KIND["Hallowed Priest"]
                    if case in ("moorland_first_strike", "moorland_late_first_strike"):
                        if action.kind == 14:
                            phase = (TurnPhase.BEGIN_COMBAT if case == "moorland_first_strike" else TurnPhase.FIRST_COMBAT_DAMAGE)
                            return native.phase == phase.value
                        if action.kind == 5:
                            return native.cards[action.target].kind == KIND["Moorland Inquisitor"]
                    if action.kind in (4, 5):
                        return True
                    if case in ("combat_block_removed", "combat_trample_unblocked") and native.phase == TurnPhase.DECLARE_BLOCKERS.value:
                        return action.kind == 1 and action.target == 3
                    if case == "combat_attacker_removed" and native.phase == TurnPhase.DECLARE_ATTACKERS.value:
                        return action.kind == 1 and action.target == 2
                    return False
                selected = [next((action for action in actions if preferred(action)), actions[0])]
        for action in selected:
            assert dll.apply(position, action), (prefix, action.key())
            edges += 1
            visit((*prefix, action.key()))
            assert dll.undo(position, mark)
            dll.image(position, c.byref(native))
            assert bytes(native) == before and dll.hash(position) == key, prefix

    visit(())
    if case in ("warleader_lifelink", "warleader_lki", "token_reuse", "moorland_first_strike", "moorland_late_first_strike"):
        assert exercised, f"Scenario {case} missed its expected interaction"
    return edges


def run(dll, case, repeat):
    root = python_position(case, ())
    position = dll.create(c.byref(root[0]))
    if not position:
        raise RuntimeError("Root rejected by the native library")
    try:
        edges = compare(dll, position, case, root)
        result = SearchResult()
        original_hash = dll.hash(position)
        timings = []
        for index in range(repeat + 1):
            started = perf_counter_ns()
            ok = dll.search(position, 128, 8, c.byref(result))
            elapsed = perf_counter_ns() - started
            assert ok and result.trajectories == 128 and result.choice.key() in root[1]
            assert dll.hash(position) == original_hash and dll.mark(position) == 0
            if index:
                timings.append(elapsed / 1_000)
        after = PositionImage()
        dll.image(position, c.byref(after))
        assert bytes(after) == bytes(root[0])
        print(f"{case}: {edges} equivalent edges, choice={result.choice.key()}, "
              f"{result.trajectories} trajectories, {result.nodes} nodes, {result.advances} advances, "
              f"{result.max_undo} peak undo writes, median {median(timings):.1f} us")
    finally:
        dll.destroy(position)


def check_zone_moves(dll):
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    cards = []
    for name, owner, zone in (
        ("Serra Angel", 0, ZoneType.BATTLEFIELD),
        ("Pacifism", 1, ZoneType.BATTLEFIELD),
        ("Malakir Cullblade", 1, ZoneType.BATTLEFIELD),
        ("Island", 0, ZoneType.DECK),
        ("Forest", 0, ZoneType.DECK),
        ("Swamp", 0, ZoneType.DECK),
    ):
        card = Card(CATALOG[name], state.players[owner])
        card.owner.add_card(card, zone)
        card.controlled_since = 0
        cards.append(card)
    cards[1].attach(cards[0], state)
    controller.card_ids = state.card_ids = {id(card): index for index, card in enumerate(cards)}
    state.roster = len(cards)
    engine = ReferenceResolutionEngine(controller)
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position, "Reference zone-movement position rejected"
    actual = PositionImage()
    try:
        assert not dll.move_card(position, 0, ZONE[ZoneType.STACK])
        assert not dll.move_card(position, len(cards), ZONE[ZoneType.EXILE])
        assert not dll.mark(position)
        for slot, destination in (
            (4, ZoneType.EXILE),         # Unlink the middle of the library.
            (3, ZoneType.EXILE),         # Remove the last card in the linked order.
            (5, ZoneType.HAND),          # Remove the head of the singleton library.
            (4, ZoneType.DECK),          # Restore a library from exile.
            (5, ZoneType.DECK),          # Put a card from hand on top.
            (0, ZoneType.EXILE),         # An Aura falls off; no creature dies.
            (0, ZoneType.BATTLEFIELD),   # A new incarnation with no old attachments.
            (0, ZoneType.GRAVEYARD),     # Death does trigger Malakir Cullblade.
            (0, ZoneType.HAND),
        ):
            card = cards[slot]
            before = project_position(state, cards, controller, True, 0)
            mark, key = dll.mark(position), dll.hash(position)
            outcome = engine.resolve_simultaneous(state, (MoveCardOperation(
                ResolutionContext(controller=card.owner), card, destination),))
            assert outcome.success
            expected = project_position(state, cards, controller, True, 0)
            assert dll.move_card(position, slot, ZONE[destination])
            dll.image(position, c.byref(actual))
            assert bytes(expected) == bytes(actual), (slot, destination, [
                (i, a, b) for i, (a, b) in enumerate(zip(bytes(expected), bytes(actual))) if a != b][:16])
            assert dll.hash(position) == dll.recompute_hash(position)
            imported = dll.create(c.byref(actual))
            assert imported
            try:
                assert dll.hash(imported) == dll.hash(position)
            finally:
                dll.destroy(imported)
            assert dll.undo(position, mark)
            dll.image(position, c.byref(actual))
            assert bytes(before) == bytes(actual) and dll.hash(position) == key
            assert dll.move_card(position, slot, ZONE[destination])
    finally:
        dll.destroy(position)
    print("9 reversible zone moves matched the Python rules")


def check_control_changes(dll):
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    cards = []
    for name, owner, zone in (
        ("World Shaper", 0, ZoneType.BATTLEFIELD),
        ("Forest", 0, ZoneType.GRAVEYARD),
        ("Swamp", 1, ZoneType.GRAVEYARD),
        ("Mountain", 1, ZoneType.BATTLEFIELD),
        ("Shock", 0, ZoneType.HAND),
        ("Spiritual Guardian", 0, ZoneType.EXILE),
    ):
        card = Card(CATALOG[name], state.players[owner])
        card.owner.add_card(card, zone)
        card.controlled_since = 0
        cards.append(card)
    controller.card_ids = state.card_ids = {id(card): index for index, card in enumerate(cards)}
    state.roster = len(cards)
    engine = ReferenceResolutionEngine(controller)
    processor = ActionProcessor(engine)

    def replay(*choices):
        controller.prefix = iter(choices)
        try:
            PriorityWindow(state, PriorityWindowContext(True), processor).run()
        except DecisionReached as pause:
            return set(pause.actions)
        raise AssertionError("Control test unexpectedly left its priority window")

    def snapshot():
        return project_position(state, cards, controller, True, 0)

    root = snapshot()
    position = dll.create(c.byref(root))
    assert position
    actual = PositionImage()

    def verify():
        dll.image(position, c.byref(actual))
        expected = snapshot()
        assert bytes(expected) == bytes(actual), [
            (i, a, b) for i, (a, b) in enumerate(zip(bytes(expected), bytes(actual))) if a != b][:16]
        assert dll.hash(position) == dll.recompute_hash(position)
        imported = dll.create(c.byref(actual))
        assert imported
        try:
            assert dll.hash(imported) == dll.hash(position)
        finally:
            dll.destroy(imported)

    try:
        assert all(action[0] != 1 for action in replay())
        assert not dll.change_control(position, 1, 1)  # A card in the graveyard.
        assert not dll.change_control(position, 0, 2)
        assert dll.mark(position) == 0
        for slot, actor in ((0, 1), (3, 0)):
            cards[slot].set_controller(state.players[actor])
            assert dll.change_control(position, slot, actor)
            verify()
        menu = replay()
        assert (1, 4, CAPACITY + 1) in menu  # Mana comes from the stolen Mountain.
        count = dll.actions(position, None, 0)
        choices = (Action * count)()
        assert dll.actions(position, choices, count) == count
        assert {action.key() for action in choices} == menu

        shaper = cards[0]
        engine.resolve_simultaneous(state, (MoveCardOperation(
            ResolutionContext(controller=shaper.get_controller(state)), shaper, ZoneType.GRAVEYARD),))
        assert dll.move_card(position, 0, ZONE[ZoneType.GRAVEYARD])
        verify()
        assert actual.cards[0].owner == 0 and not actual.cards[0].control_changed
        assert actual.stack[0].controller_override == 2
        replay(PASS, PASS)
        assert dll.apply(position, Action(*PASS)) and dll.apply(position, Action(*PASS))
        verify()
        assert actual.cards[1].zone == ZONE[ZoneType.GRAVEYARD]
        assert actual.cards[2].zone == ZONE[ZoneType.BATTLEFIELD] and actual.cards[2].tapped

        entry = BattlefieldEntry(1, 1, 2)
        illegal = BattlefieldEntry(2, 1, 2)
        mark = dll.mark(position)
        assert not dll.enter_battlefield(position, 5, c.byref(illegal)) and dll.mark(position) == mark
        guardian = cards[5]
        operation = MoveCardOperation(ResolutionContext(controller=state.players[1]), guardian, ZoneType.BATTLEFIELD)
        operation.entry_controller = state.players[1]
        operation.entry_tapped = True
        operation.entry_counters = {CounterType.PLUS_ONE: 2}
        assert engine.resolve_simultaneous(state, (operation,)).success
        assert dll.enter_battlefield(position, 5, c.byref(entry))
        verify()
        assert actual.cards[5].control_changed and actual.cards[5].tapped and actual.cards[5].plus_counters == 2
        assert actual.stack[0].controller_override == 2
        replay(PASS, PASS)
        assert dll.apply(position, Action(*PASS)) and dll.apply(position, Action(*PASS))
        verify()
        assert tuple(actual.life) == (20, 24)

        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(root) and dll.hash(position) == dll.recompute_hash(position)
    finally:
        dll.destroy(position)
    print("Control, mana, prepared entry, and the controllers of entry and death triggers matched Python")


def check_trigger_continuation_source_amounts(dll):
    z = ZoneType
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    player = state.players[0]
    keeper = Card(CATALOG["Echo Keeper"], player)
    player.add_card(keeper, z.BATTLEFIELD)
    keeper.state.counters[CounterType.PLUS_ONE] = 2
    controller.card_ids = state.card_ids = {id(keeper): 0}
    state.roster = 1
    root = project_position(state, [keeper], controller, True, 0)
    native = dll.create(c.byref(root))
    assert native
    engine = ReferenceResolutionEngine(controller)
    try:
        for zone in (z.GRAVEYARD, z.BATTLEFIELD):
            assert dll.move_card(native, 0, ZONE[zone])
            assert engine.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=player),
                                                                       keeper, zone),)).success
        actual = PositionImage()
        dll.image(native, c.byref(actual))
        assert not actual.cards[0].plus_counters and actual.cards[0].revision > actual.stack[0].source_revision
        assert (actual.stack[0].source_facts.toughness, actual.stack[0].source_facts.counters) == (5, 2)
        restored = dll.create(c.byref(actual))
        assert restored
        try:
            for _ in range(2):
                assert dll.apply(native, Action(*PASS)) and dll.apply(restored, Action(*PASS))
            assert dll.hash(native) == dll.hash(restored) == dll.recompute_hash(native)
        finally:
            dll.destroy(restored)
        controller.prefix = iter((PASS, PASS))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        dll.image(native, c.byref(actual))
        assert actual.life[0] == player.health == 27
        assert dll.undo(native, 0)
        dll.image(native, c.byref(actual))
        assert bytes(root) == bytes(actual)
    finally:
        dll.destroy(native)
    print("A trigger continuation read toughness and counters from the departed incarnation")


def check_dynamic_type_dependencies(dll):
    z = ZoneType
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    first.mana_pool.add({ManaType.GREEN: 2})
    cards = [Card(CATALOG[name], second if i == 1 else first) for i, name in enumerate(
        ("Echo Warden", "Sanitarium Skeleton", "Ground Charter", "Forge Charter", "Serra Angel"))]
    for card, zone in zip(cards, (z.BATTLEFIELD, z.BATTLEFIELD, z.HAND, z.HAND, z.EXILE), strict=True):
        card.owner.add_card(card, zone)
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    state.roster = len(cards)
    root = project_position(state, cards, controller, True, 0)
    native = dll.create(c.byref(root))
    assert native
    engine = ReferenceResolutionEngine(controller)
    flags = {CardType.CREATURE: 1, CardType.LAND: 2, CardType.ARTIFACT: 4}
    reference_types = lambda card: sum(flags[kind] for kind in card.get_types(state))

    try:
        prefix = ((1, 2, -1), PASS, PASS, (1, 3, -1), PASS, PASS)
        controller.prefix = iter(prefix)
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        for action in prefix:
            assert dll.apply(native, Action(*action))
        assert dll.permanent_types(native, 0) == reference_types(cards[0]) == 7
        assert dll.permanent_types(native, 1) == reference_types(cards[1]) == 5
        mark = dll.mark(native)
        old_key = dll.hash(native)
        actual = PositionImage()
        dll.image(native, c.byref(actual))
        assert actual.dynamic_type_count == actual.type_layer_count == 2
        restored = dll.create(c.byref(actual))
        assert restored
        try:
            assert dll.permanent_types(restored, 0) == 7
            assert dll.hash(restored) == old_key
        finally:
            dll.destroy(restored)
        assert dll.change_control(native, 1, 0)
        cards[1].set_controller(first)
        state.synchronise_registers()
        assert dll.permanent_types(native, 1) == reference_types(cards[1]) == 7, (
            dll.permanent_types(native, 1), reference_types(cards[1]))
        assert dll.move_card(native, 4, ZONE[z.BATTLEFIELD])
        assert engine.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=first),
                                                                    cards[4], z.BATTLEFIELD),)).success
        assert dll.permanent_types(native, 4) == reference_types(cards[4]) == 7
        assert dll.move_card(native, 0, ZONE[z.GRAVEYARD])
        assert engine.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=first),
                                                                    cards[0], z.GRAVEYARD),)).success
        old = state.stack.items[-1].action_resolution.context.source_last_known
        dll.image(native, c.byref(actual))
        assert actual.stack_size == 1
        assert actual.stack[0].source_facts.types == sum(flags[kind] for kind in old.types) == 7
        assert dll.undo(native, mark)
        assert dll.permanent_types(native, 1) == 5 and not dll.permanent_types(native, 4)
        assert dll.hash(native) == old_key == dll.recompute_hash(native)
        assert dll.undo(native, 0)
        dll.image(native, c.byref(actual))
        assert bytes(actual) == bytes(root)
    finally:
        dll.destroy(native)
    print("Dynamic type dependencies followed controls and entrants and matched Python")


def check_type_layers(dll):
    z = ZoneType
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    first.mana_pool.add({ManaType.GREEN: 3})
    second.mana_pool.add({ManaType.RED: 2, ManaType.BLUE: 1})
    names = ("Forest", "Second Shape", "Quiet Form", "Shock", "Shock", "Return to Nature")
    cards = [Card(CATALOG[name], first if i in (0, 1, 5) else second) for i, name in enumerate(names)]
    land = cards[0]
    for i, card in enumerate(cards):
        card.owner.add_card(card, z.BATTLEFIELD if i == 0 else z.HAND)
    land.controlled_since = 1
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    state.roster = len(cards)
    root = project_position(state, cards, controller, True, 0)
    native = dll.create(c.byref(root))
    assert native
    engine = ReferenceResolutionEngine(controller)
    processor = ActionProcessor(engine)

    def step(*choices):
        controller.prefix = iter(choices)
        try:
            PriorityWindow(state, PriorityWindowContext(True), processor).run()
        except DecisionReached as pause:
            result = set(pause.actions)
        else:
            raise AssertionError("missed the expected priority boundary")
        for item in choices:
            assert dll.apply(native, Action(*item)), item
        size = dll.actions(native, None, 0)
        actions = (Action * size)()
        assert dll.actions(native, actions, size) == size
        assert result == {action.key() for action in actions}
        return result

    try:
        assert (1, 5, 0, 1 << 16) in step((1, 1, 0), PASS, PASS)
        assert land.get_types(state) == {CardType.LAND, CardType.CREATURE, CardType.ARTIFACT}
        assert (land.get_power(state), land.get_toughness(state)) == (3, 3)
        actual = PositionImage()
        dll.image(native, c.byref(actual))
        assert actual.layer_change_count == 2 and actual.type_layer_count == 1

        # Animation uses the turn when the permanent came under control.
        for controlled_since in (1, 3):
            combat = PositionImage.from_buffer_copy(bytes(actual))
            combat.phase = TurnPhase.BEGIN_COMBAT.value
            combat.main_phase = 0
            combat.menu_flags = 1
            combat.cards[0].controlled_since = controlled_since
            probe = dll.create(c.byref(combat))
            assert probe
            try:
                size = dll.actions(probe, None, 0)
                offered = (Action * size)()
                assert dll.actions(probe, offered, size) == size
                assert ((12, 0, -1) in {action.key() for action in offered}) == (controlled_since < combat.turn)
                assert dll.apply(probe, Action(*PASS)) and dll.apply(probe, Action(*PASS))
                dll.image(probe, c.byref(combat))
                assert (combat.decision == 1) == (controlled_since < combat.turn)
            finally:
                dll.destroy(probe)

        stale_image = PositionImage.from_buffer_copy(bytes(actual))
        stale_target = dll.create(c.byref(stale_image))
        assert stale_target
        try:
            for action in (PASS, (1, 3, 0), (1, 2, 0), PASS, PASS):
                assert dll.apply(stale_target, Action(*action))
            dll.image(stale_target, c.byref(stale_image))
            assert stale_image.stack_size == 1
            imported = dll.create(c.byref(stale_image))
            assert imported
            try:
                assert dll.apply(imported, Action(*PASS)) and dll.apply(imported, Action(*PASS))
                dll.image(imported, c.byref(stale_image))
                assert not stale_image.stack_size and not stale_image.cards[0].damage
            finally:
                dll.destroy(imported)
        finally:
            dll.destroy(stale_target)

        step(PASS, (1, 3, 0), PASS, PASS)
        assert land.state.damage_marked == 2
        choices = step(PASS, (1, 2, 0), PASS, PASS)
        assert {(1, 5, 0, 1 << 16), (1, 5, 0, 2 << 16)} <= choices
        assert land.get_types(state) == {CardType.LAND, CardType.ARTIFACT, CardType.ENCHANTMENT}
        assert (1, 4, 0) not in step(PASS)
        dll.image(native, c.byref(actual))
        assert actual.cards[0].damage == 2 and actual.type_layer_count == 2
        assert dll.hash(native) == dll.recompute_hash(native)
        copied = dll.create(c.byref(actual))
        assert copied
        try:
            assert dll.hash(copied) == dll.hash(native)
        finally:
            dll.destroy(copied)

        actual.phase = TurnPhase.END_STEP.value
        actual.priority = actual.active
        actual.main_phase = actual.passes = 0
        cleanup = dll.create(c.byref(actual))
        assert cleanup
        try:
            assert dll.apply(cleanup, Action(*PASS)) and dll.apply(cleanup, Action(*PASS))
            dll.image(cleanup, c.byref(actual))
            assert not actual.type_layer_count and not actual.layer_change_count and not actual.cards[0].damage
        finally:
            dll.destroy(cleanup)
        assert dll.undo(native, 0)
        dll.image(native, c.byref(actual))
        assert bytes(root) == bytes(actual)
    finally:
        dll.destroy(native)
    print("Type layers updated target menus, combat, cleanup, import and undo")


def check_layer_dependencies(dll):
    from game.game_state.modifier import (
        AddIntModifier, ContinuousEffect, ContinuousEffectDefinition, ContinuousEffectState, DynamicTargetingStrategy,
        MultiplyIntModifier, PermanentDuration,
    )
    from game.game_state.registers.card_register import IK_ZONE
    from game.stat_type import STAT_POWER
    from game.target.target_spec import QueryTargetSpec
    from helper.query_system.query import EqQuery

    z = ZoneType
    for cycle, expected_power in ((False, 7), (True, 10)):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        player = state.players[0]
        warden = Card(CATALOG["Echo Warden"], player)
        player.add_card(warden, z.BATTLEFIELD)
        controller.card_ids = state.card_ids = {id(warden): 0}
        state.roster = 1
        root = project_position(state, [warden], controller, True, 0)
        query = DynamicTargetingStrategy(QueryTargetSpec(EqQuery(IK_ZONE, z.BATTLEFIELD)))
        rows = (("a", AddIntModifier(3), ("b",)), ("b", MultiplyIntModifier(2), ("a",) if cycle else ()))
        for key, modifier, dependencies in rows:
            definition = ContinuousEffectDefinition(PermanentDuration(), warden, state.time_stamp, query,
                {STAT_POWER: (modifier,)}, depends_on=frozenset(dependencies))
            state.add_continuous_effect(ContinuousEffect(key, definition, ContinuousEffectState(set())))
        state.synchronise_registers()
        assert warden.get_power(state) == expected_power
        revision = root.cards[0].revision
        root.layer_change_count = 2
        root.layer_changes[0] = BoundLayerChange(1, revision, 0, LayerChange(2, 3, 0, 0, 0, 1, 2))
        root.layer_changes[1] = BoundLayerChange(1, revision, 0, LayerChange(3, 2, 1, 0, 0, 2, int(cycle)))
        native = dll.create(c.byref(root))
        assert native
        try:
            assert dll.move_card(native, 0, ZONE[z.GRAVEYARD])
            actual = PositionImage()
            dll.image(native, c.byref(actual))
            assert actual.stack[0].source_facts.power == expected_power
            assert dll.hash(native) == dll.recompute_hash(native)
            assert dll.undo(native, 0)
            dll.image(native, c.byref(actual))
            assert bytes(root) == bytes(actual)
        finally:
            dll.destroy(native)
    print("Native intra-layer dependencies and cycles matched Python")


def check_temporary_control_and_ability_loss(dll):
    z = ZoneType
    for creature_name in ("Jungle Delver", "Echo Warden"):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        player, opponent = state.players
        player.mana_pool.add({ManaType.BLACK: 1, ManaType.GREEN: 4})
        target = Card(CATALOG[creature_name], opponent)
        spell = Card(CATALOG["Borrowed Silence"], player)
        opponent.add_card(target, z.BATTLEFIELD)
        player.add_card(spell, z.HAND)
        cards = [target, spell]
        controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
        state.roster = len(cards)
        root = project_position(state, cards, controller, True, 0)
        native = dll.create(c.byref(root))
        assert native
        reference = ReferenceResolutionEngine(controller)
        try:
            prefix = ((1, 1, 0), PASS, PASS)
            controller.prefix = iter(prefix)
            try:
                PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(reference)).run()
            except DecisionReached as pause:
                assert list(pause.actions) == [PASS]
            else:
                raise AssertionError("did not reach post-resolution priority")
            for action in prefix:
                assert dll.apply(native, Action(*action))
            actual = PositionImage()
            dll.image(native, c.byref(actual))
            assert target.get_controller(state) is player and actual.cards[0].control_changed
            assert target.controlled_since == actual.cards[0].controlled_since == state.turn.number
            assert actual.layer_change_count == 2 and actual.layer_changes[0].base_controller == 2
            assert not dll.apply(native, Action(14, 0, -1))
            assert dll.hash(native) == dll.recompute_hash(native)

            # Cleanup can restore the base controller, including an underlying change applied during the effect.
            for update_base in (False, True):
                cleanup = PositionImage.from_buffer_copy(actual)
                cleanup.phase = TurnPhase.END_STEP.value
                cleanup.main_phase = 0
                restored = dll.create(c.byref(cleanup))
                assert restored
                try:
                    if update_base:
                        assert dll.change_control(restored, 0, 0)
                    assert dll.apply(restored, Action(*PASS)) and dll.apply(restored, Action(*PASS))
                    dll.image(restored, c.byref(cleanup))
                    assert not cleanup.layer_change_count and cleanup.cards[0].control_changed == int(update_base)
                    assert dll.hash(restored) == dll.recompute_hash(restored)
                finally:
                    dll.destroy(restored)

            assert dll.move_card(native, 0, ZONE[z.GRAVEYARD])
            assert reference.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=player),
                                                                           target, z.GRAVEYARD),)).success
            dll.image(native, c.byref(actual))
            assert not actual.layer_change_count and actual.stack_size == len(state.stack.items) == 0
            assert dll.undo(native, 0)
            dll.image(native, c.byref(actual))
            assert bytes(actual) == bytes(root)
        finally:
            dll.destroy(native)
    print("Temporary control, suppression, cleanup and a departing source matched Python")


def check_layers_composite_and_source_facts(dll):
    z = ZoneType
    for own_life, other_life, strike_target, queued_damage in ((10, 20, 0, 1), (13, 20, 1, 0), (13, 13, 1, 1)):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        player, opponent = state.players
        player.health, opponent.health = own_life, other_life
        player.mana_pool.add({ManaType.BLACK: 2})
        warden = Card(CATALOG["Echo Warden"], player)
        skeleton = Card(CATALOG["Sanitarium Skeleton"], opponent)
        ritual = Card(CATALOG["Layer Ritual"], player)
        for card, zone in ((warden, z.BATTLEFIELD), (skeleton, z.BATTLEFIELD), (ritual, z.HAND)):
            card.owner.add_card(card, zone)
        cards = [warden, skeleton, ritual]
        controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
        state.roster = len(cards)
        root = project_position(state, cards, controller, True, 0)
        native = dll.create(c.byref(root))
        assert native
        engine = ReferenceResolutionEngine(controller)
        processor = ActionProcessor(engine)

        def step(*actions):
            controller.prefix = iter(actions)
            try:
                PriorityWindow(state, PriorityWindowContext(True), processor).run()
            except DecisionReached as pause:
                return set(pause.actions)
            raise AssertionError("layer fixture escaped the priority window")

        try:
            count = dll.actions(native, None, 0)
            native_menu = (Action * count)()
            assert dll.actions(native, native_menu, count) == count
            casts = {action.key() for action in native_menu if action.kind == 1}
            python_casts = {action for action in step() if action[0] == 1}
            assert casts == python_casts, (casts - python_casts, python_casts - casts)
            assert any(action[3] == 2 << 16 for action in casts) == (own_life <= 12)
            cast = (1, 2, 0, 1 << 16, strike_target, -1)
            recover = (1, 2, 0, 2 << 16)
            if own_life <= 12:
                for choice in (recover, PASS, PASS):
                    assert dll.apply(native, Action(*choice))
                image = PositionImage()
                dll.image(native, c.byref(image))
                assert image.life[0] == own_life + 2 and image.layer_change_count == 5
                assert dll.undo(native, 0)
                # A legal first target still resolves if the second target leaves the battlefield.
                assert dll.apply(native, Action(1, 2, 0, 1 << 16, 1))
                assert dll.move_card(native, 1, ZONE[z.GRAVEYARD])
                assert dll.apply(native, Action(*PASS)) and dll.apply(native, Action(*PASS))
                dll.image(native, c.byref(image))
                assert image.cards[1].zone == ZONE[z.GRAVEYARD] and image.layer_change_count == 5
                assert dll.undo(native, 0)
            else:
                assert not dll.apply(native, Action(*recover))
            step(cast, PASS, PASS)
            for choice in (cast, PASS, PASS):
                assert dll.apply(native, Action(*choice))
            assert (warden.get_power(state), warden.get_toughness(state)) == (4, 5)
            assert warden.has_keyword(state, "lifelink") and not warden.has_keyword(state, "flying")
            image = PositionImage()
            dll.image(native, c.byref(image))
            assert image.layer_change_count == 5
            assert image.cards[strike_target].damage == cards[strike_target].state.damage_marked == queued_damage
            assert dll.hash(native) == dll.recompute_hash(native)
            mark = dll.mark(native)
            saved = bytes(image)
            imported = dll.create(c.byref(image))
            assert imported
            try:
                assert dll.hash(imported) == dll.hash(native)
            finally:
                dll.destroy(imported)
            cleanup = PositionImage.from_buffer_copy(saved)
            cleanup.phase = TurnPhase.END_STEP.value
            cleanup.main_phase = 0
            expired = dll.create(c.byref(cleanup))
            assert expired
            try:
                assert dll.apply(expired, Action(*PASS)) and dll.apply(expired, Action(*PASS))
                dll.image(expired, c.byref(cleanup))
                assert cleanup.layer_change_count == 0
                assert dll.hash(expired) == dll.recompute_hash(expired)
            finally:
                dll.destroy(expired)
            assert dll.move_card(native, 0, ZONE[z.GRAVEYARD])
            assert engine.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=player),
                                                                       warden, z.GRAVEYARD),)).success
            context = state.stack.items[-1].action_resolution.context
            facts = context.source_last_known
            assert facts is not None and facts.zone_revision < warden.zone_revision
            dll.image(native, c.byref(image))
            assert image.stack_size == 1 and image.layer_change_count == 0
            saved_facts = image.stack[0].source_facts
            assert (saved_facts.kind, saved_facts.power, saved_facts.toughness) == (KIND[warden.name], facts.power, facts.toughness)
            assert saved_facts.keywords == sum(KEYWORDS[key] for key in facts.keywords)
            if own_life == 10:
                # A new incarnation of the same slot cannot replace the departing incarnation's facts.
                assert dll.move_card(native, 0, ZONE[z.BATTLEFIELD])
                assert engine.resolve_simultaneous(state, (MoveCardOperation(ResolutionContext(controller=player),
                                                                           warden, z.BATTLEFIELD),)).success
                assert warden.get_power(state) == 2
                dll.image(native, c.byref(image))
                assert image.cards[0].revision > image.stack[0].source_revision
            imported = dll.create(c.byref(image))
            assert imported
            try:
                assert dll.hash(imported) == dll.hash(native) == dll.recompute_hash(native)
                for _ in range(2):
                    assert dll.apply(native, Action(*PASS)) and dll.apply(imported, Action(*PASS))
                assert dll.hash(imported) == dll.hash(native)
            finally:
                dll.destroy(imported)
            step(PASS, PASS)
            dll.image(native, c.byref(image))
            assert image.life[0] == player.health == own_life + 4
            assert dll.undo(native, mark)
            dll.image(native, c.byref(image))
            assert bytes(image) == saved and dll.hash(native) == dll.recompute_hash(native)
            assert dll.undo(native, 0)
            dll.image(native, c.byref(image))
            assert bytes(image) == bytes(root)
        finally:
            dll.destroy(native)
    print("Conditional composite modes, layer order and a departed trigger source matched Python")


def check_zone_entry_transforms(dll):
    from game.game_actions.resolution.entry_replacements import enters_tapped, enters_under_control, enters_with_counters

    class EntryChoices(ScriptedController):
        def _validated_decision(self, request):
            if isinstance(request, ReplacementAcceptanceRequest):
                assert request.player.idx == 1 and request.effect.key == "tap after gaining control"
                return DecisionResult(ReplacementAcceptanceOption(True))
            return super()._validated_decision(request)

    z = ZoneType
    controller = EntryChoices(((1, 0, -1), PASS, PASS), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    first.mana_pool.add({ManaType.GREEN: 2})
    card = Card(CATALOG["Elvish Visionary"], first)
    first.add_card(card, z.HAND)
    controller.card_ids = state.card_ids = {id(card): 0}
    state.roster = 1
    root = project_position(state, [card], controller, True, 0)
    position = dll.create(c.byref(root))
    assert position

    rules = (
        ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 0, 1, 1, source_zone=ZONE[z.STACK], transform=3, amount=1),
        ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 1, 1, 3, 1, source_zone=ZONE[z.STACK], transform=1),
        ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 1, 1, 4, source_zone=ZONE[z.STACK], transform=2, amount=2),
    )
    def on_stack(_state, _effect, operation):
        return operation.card.zone is z.STACK

    def second_controls_entry(state, effect, operation):
        return on_stack(state, effect, operation) and operation.entry_controller is second

    state.replacement_rules = [
        enters_under_control("take control on entry", lambda *_: second, predicate=on_stack, uses=1).bind(),
        enters_tapped("tap after gaining control", self_only=False, predicate=second_controls_entry,
                      priority=3, uses=1, optional=True).bind(),
        enters_with_counters("counters after tapping", CounterType.PLUS_ONE, 2, self_only=False,
                            predicate=second_controls_entry, priority=4, uses=1).bind(),
    ]
    try:
        for rule in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        before = PositionImage()
        dll.image(position, c.byref(before))
        mark, key = dll.mark(position), dll.hash(position)
        for step in ((1, 0, -1), PASS, PASS):
            assert dll.apply(position, Action(*step))
        frame = PositionImage()
        dll.image(position, c.byref(frame))
        assert frame.replacement.decision == 15 and frame.replacement.actor == 1
        assert frame.replacement.requested_zone == ZONE[z.BATTLEFIELD] and frame.replacement.selected_rule == 1
        restored = dll.create(c.byref(frame))
        assert restored
        try:
            assert dll.apply(restored, Action(26, 0, 1))
            declined = PositionImage()
            dll.image(restored, c.byref(declined))
            assert not declined.cards[0].tapped and declined.cards[0].plus_counters == 2
        finally:
            dll.destroy(restored)
        assert dll.apply(position, Action(25, 0, 1))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(ReferenceResolutionEngine(controller))).run()
        except DecisionReached:
            pass
        expected = project_position(state, [card], controller, True, 0)
        expected.zone_replacement_count = len(rules)
        for index, (rule, rule_python) in enumerate(zip(rules, state.replacement_rules)):
            rule.uses = rule_python.remaining_uses
            expected.zone_replacements[index] = rule
        dll.image(position, c.byref(frame))
        assert (frame.cards[0].control_changed, frame.cards[0].tapped, frame.cards[0].plus_counters) == (1, 1, 2)
        assert frame.stack_size == 1 and frame.stack[0].controller_override == 2
        assert bytes(frame) == bytes(expected)
        assert dll.recompute_hash(position) == dll.hash(position)
        assert dll.undo(position, mark)
        dll.image(position, c.byref(frame))
        assert bytes(frame) == bytes(before) and dll.hash(position) == key
    finally:
        dll.destroy(position)
    print("Entry control, tap and counters matched Python, including optional replay and trigger controller")


def check_final_zone_dispatch(dll):
    z = ZoneType
    for final in (z.DECK, z.GRAVEYARD):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        cards = []
        for name, player, zone in (("Sanitarium Skeleton", 0, z.BATTLEFIELD),
                                   ("Malakir Cullblade", 1, z.BATTLEFIELD),
                                   ("Island", 0, z.DECK)):
            card = Card(CATALOG[name], state.players[player])
            card.owner.add_card(card, zone)
            cards.append(card)
        controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
        state.roster = len(cards)
        root = project_position(state, cards, controller, True, 0)
        position = dll.create(c.byref(root))
        assert position
        try:
            rule = ZoneReplacement(ZONE[z.EXILE], ZONE[final], 0, 1, 4)
            python_rule = replace_zone("redirect exile", z.BATTLEFIELD, z.EXILE, final, uses=1).bind()
            state.replacement_rules.append(python_rule)
            assert dll.install_zone_replacement(position, c.byref(rule))
            assert dll.move_card(position, 0, ZONE[z.EXILE])
            engine = ReferenceResolutionEngine(controller)
            assert engine.resolve_simultaneous(state, (MoveCardOperation(
                ResolutionContext(controller=cards[0].owner), cards[0], z.EXILE,
            ),)).success
            expected = project_position(state, cards, controller, True, 0)
            expected.zone_replacement_count = 1
            rule.uses = python_rule.remaining_uses
            expected.zone_replacements[0] = rule
            actual = PositionImage()
            dll.image(position, c.byref(actual))
            assert bytes(expected) == bytes(actual)
            assert actual.library_top[0] == (0 if final is z.DECK else 2)
            assert actual.stack_size == (1 if final is z.GRAVEYARD else 0)
            assert dll.undo(position, 0)
            dll.image(position, c.byref(actual))
            assert bytes(actual) == bytes(root)
        finally:
            dll.destroy(position)
    print("Redirects to library or graveyard matched Python library links, death triggers and undo")


def check_projected_entry_conditions(dll):
    from game.game_actions.resolution.entry_replacements import enters_tapped, enters_under_control, enters_with_counters

    z = ZoneType
    prefix = ((1, 0, -1), PASS, PASS, (1, 1, -1), PASS, PASS)
    controller = ScriptedController(prefix, 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    first.mana_pool.add({ManaType.GREEN: 2})
    cards = [Card(CATALOG[name], first) for name in ("Ground Charter", "Forge Charter", "Serra Angel", "Sworn Guardian")]
    for card, zone in zip(cards, (z.HAND, z.HAND, z.EXILE, z.EXILE), strict=True):
        first.add_card(card, zone)
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    state.roster = len(cards)
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    engine = ReferenceResolutionEngine(controller)
    try:
        PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
    except DecisionReached:
        pass
    try:
        for step in prefix:
            assert dll.apply(position, Action(*step))
        before = PositionImage()
        dll.image(position, c.byref(before))
        mark, key = dll.mark(position), dll.hash(position)
        exile = ZONE[z.EXILE]
        battlefield = ZONE[z.BATTLEFIELD]
        provider = ReplacementSource(3, before.cards[2].revision, 1 << exile)
        rules = (
            ZoneReplacement(battlefield, 0, -1, 1, 1, provider=provider, source_zone=exile, transform=3,
                            amount=1, entry_condition=EntryCondition(required_types=6, self_only=1)),
            ZoneReplacement(battlefield, 0, -1, 1, 2, source_zone=exile, transform=2, amount=2,
                            entry_condition=EntryCondition(required_types=5, excluded_types=2,
                                                           maximum_counters_plus_one=1)),
            ZoneReplacement(battlefield, 0, -1, 1, 3, source_zone=exile, transform=1,
                            entry_condition=EntryCondition(required_types=4, excluded_types=2,
                                                           minimum_counters=2, tap=1)),
        )

        def projected_match(required, excluded=(), counter_bounds=None):
            def matches(state, effect, operation):
                if operation.card.zone is not z.EXILE:
                    return False
                card, view = operation.entry_characteristics(state)
                types = card.get_types(view)
                counters = operation.entry_counters.get(CounterType.PLUS_ONE, 0)
                return (all(t in types for t in required) and all(t not in types for t in excluded)
                        and (counter_bounds is None or counter_bounds[0] <= counters <= counter_bounds[1]))
            return matches

        artifact, land, creature = CardType.ARTIFACT, CardType.LAND, CardType.CREATURE
        state.replacement_rules = [
            enters_under_control("self control", lambda *_: second, self_only=True,
                                 predicate=projected_match((land, artifact)), uses=1).bind(cards[2]),
            enters_with_counters("projected counter entry", CounterType.PLUS_ONE, 2, self_only=False,
                                predicate=projected_match((artifact, creature), (land,), (0, 0)),
                                priority=2, uses=1).bind(),
            enters_tapped("projected tapped entry", self_only=False,
                          predicate=projected_match((artifact,), (land,), (2, 2)), priority=3, uses=1).bind(),
        ]
        for rule in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        # An equally eligible card from the same zone cannot consume the self-bound replacement.
        for slot in (3, 2):
            card = cards[slot]
            assert dll.move_card(position, slot, battlefield)
            assert engine.resolve_simultaneous(state, (
                MoveCardOperation(ResolutionContext(controller=first), card, z.BATTLEFIELD),
            )).success
        expected = project_position(state, cards, controller, True, 0)
        expected.layer_change_count = before.layer_change_count
        expected.dynamic_type_count = before.dynamic_type_count
        expected.type_layer_count = before.type_layer_count
        expected.layer_changes = before.layer_changes
        expected.zone_replacement_count = len(rules)
        for i, (rule, reference) in enumerate(zip(rules, state.replacement_rules, strict=True)):
            rule.uses = reference.remaining_uses
            expected.zone_replacements[i] = rule
        actual = PositionImage()
        dll.image(position, c.byref(actual))
        assert (actual.cards[2].control_changed, actual.cards[2].plus_counters, actual.cards[2].tapped) == (1, 2, 1)
        assert not actual.cards[3].control_changed and not actual.cards[3].plus_counters and not actual.cards[3].tapped
        assert dll.permanent_types(position, 2) == 5 and dll.permanent_types(position, 3) == 7
        assert bytes(actual) == bytes(expected)
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, mark) and dll.hash(position) == key
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(before)
    finally:
        dll.destroy(position)
    print("Replacement predicates saw projected types, control and counters without changing the battlefield")


def check_token_entry_replacements(dll):
    from copy import copy
    from game.game_actions.resolution.entry_replacements import enters_tapped, enters_with_counters
    from game.rules.permanents import TokenEntryOperation

    class TokenOrder(ScriptedController):
        def _validated_decision(self, request):
            if isinstance(request, ReplacementOrderRequest) and all(isinstance(op, TokenEntryOperation)
                                                                   for op in request.candidates):
                return DecisionResult(ReplacementOrderOption(tuple(reversed(request.candidates))))
            if isinstance(request, ReplacementAcceptanceRequest):
                assert request.effect.key == "counter entry"
                return DecisionResult(ReplacementAcceptanceOption(True))
            return super()._validated_decision(request)

    z = ZoneType
    prefix = ((1, 0, -1), PASS, PASS)
    controller = TokenOrder(prefix, 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first = state.players[0]
    first.mana_pool.add({ManaType.RED: 3})
    spell = Card(CATALOG["Goblin Gathering"], first)
    first.add_card(spell, z.HAND)
    controller.card_ids = state.card_ids = {id(spell): 0}
    state.roster = 1
    root = project_position(state, [spell], controller, True, 0)

    def cancel_creation(state, effect, operation):
        changed = copy(operation)
        changed.destination = z.EXILE
        return (changed,)

    def incoming_token(state, effect, operation):
        return isinstance(operation, TokenEntryOperation) and operation.destination is z.BATTLEFIELD

    state.replacement_rules = [
        ReplacementEffectDefinition("cancel creation", incoming_token, cancel_creation, priority=0, uses=1).bind(),
        enters_with_counters("counter entry", CounterType.PLUS_ONE, 2, self_only=False,
                            predicate=incoming_token, optional=True, priority=2, uses=1).bind(),
        enters_tapped("tap entry", self_only=False, predicate=incoming_token, uses=1).bind(),
    ]
    battlefield = ZONE[z.BATTLEFIELD]
    kind = EntryCondition(required_types=1)
    rules = (
        ZoneReplacement(battlefield, ZONE[z.EXILE], 0, 1, 0, source_zone=-1, entry_condition=kind),
        ZoneReplacement(battlefield, 0, 0, 1, 2, 1, source_zone=-1, transform=2, amount=2, entry_condition=kind),
        ZoneReplacement(battlefield, 0, 0, 1, 4, source_zone=-1, transform=1, entry_condition=kind),
    )
    position = dll.create(c.byref(root))
    assert position
    try:
        for rule in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        before = PositionImage()
        dll.image(position, c.byref(before))
        mark, key = dll.mark(position), dll.hash(position)
        for step in prefix:
            assert dll.apply(position, Action(*step))
        frame = PositionImage()
        dll.image(position, c.byref(frame))
        assert frame.replacement.decision == 14 and frame.card_count == 1
        assert dll.apply(position, Action(24, 2, -1))
        dll.image(position, c.byref(frame))
        assert frame.replacement.decision == 15 and frame.replacement.card == 1 and frame.card_count == 1
        imported = dll.create(c.byref(frame))
        assert imported
        try:
            assert dll.apply(position, Action(25, 1, 1))
            assert dll.apply(imported, Action(25, 1, 1))
            actual = PositionImage()
            dll.image(position, c.byref(actual))
            dll.image(imported, c.byref(frame))
            assert bytes(frame) == bytes(actual)
        finally:
            dll.destroy(imported)
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(ReferenceResolutionEngine(controller))).run()
        except DecisionReached:
            pass
        expected = project_position(state, [spell], controller, True, 0)
        expected.zone_replacement_count = len(rules)
        for i, (rule, reference) in enumerate(zip(rules, state.replacement_rules, strict=True)):
            rule.uses = reference.remaining_uses
            expected.zone_replacements[i] = rule
        assert actual.card_count == 2 and actual.cards[1].kind == KIND["Goblin"]
        assert actual.cards[1].plus_counters == 2 and actual.cards[1].tapped
        assert bytes(expected) == bytes(actual)
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, mark) and dll.hash(position) == key
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(before)
    finally:
        dll.destroy(position)
    print("Simultaneous token replacements matched Python, including redirection, reordered replay and undo")


def check_deathtouch_move_retry(dll):
    z = ZoneType
    root, _ = python_position("combat_deathtouch", ())
    rule = ZoneReplacement(ZONE[z.GRAVEYARD], ZONE[z.BATTLEFIELD], 1, 1, 4)
    python_rule = replace_zone("keep blocker once", z.BATTLEFIELD, z.GRAVEYARD, z.BATTLEFIELD,
                               predicate=lambda state, effect, move: move.card.get_controller(state).idx == 1,
                               uses=1).bind()
    prefix = (PASS,) * 6 + ((4, 2, CAPACITY + 1), PASS, PASS, (5, 3, 2), PASS, PASS)
    expected, _ = python_position("combat_deathtouch", prefix, zone_rules=(python_rule,))
    expected.zone_replacement_count = 1
    expected.zone_replacements[0] = rule
    expected.zone_replacements[0].uses = python_rule.remaining_uses

    position = dll.create(c.byref(root))
    assert position
    try:
        assert dll.install_zone_replacement(position, c.byref(rule))
        for choice in prefix:
            assert dll.apply(position, Action(*choice))
        actual = PositionImage()
        dll.image(position, c.byref(actual))
        assert bytes(expected) == bytes(actual)
        assert all(actual.cards[i].zone == ZONE[z.GRAVEYARD] for i in (2, 3))
        assert actual.zone_replacements[0].uses == 0
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(root) == bytes(actual)
    finally:
        dll.destroy(position)
    print("Canceled lethal move from deathtouch was retried after simultaneous combat damage")


def check_entry_batch_control_order(dll):
    from game.game_actions.resolution.entry_replacements import enters_under_control

    z = ZoneType
    root, _ = python_position("world_shaper", ())
    rules = (
        ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 0, -1, 1, source_zone=ZONE[z.GRAVEYARD], transform=3, amount=1),
        ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 1, 1, 1, source_zone=ZONE[z.GRAVEYARD], transform=3, amount=0),
    )
    python_rules = (
        enters_under_control("grant control", lambda state, *_: state.players[1],
                             predicate=lambda s, e, op: op.card.zone is z.GRAVEYARD and op.entry_controller is None).bind(),
        enters_under_control("keep one land", lambda state, *_: state.players[0],
                             predicate=lambda s, e, op: op.card.zone is z.GRAVEYARD
                             and op.entry_controller is s.players[1], uses=1).bind(),
    )
    prefix = ((PASS,) * 6 + ((4, 2, CAPACITY + 1), PASS, PASS, (19, 2, -1), PASS, (1, 10, 2))
              + (PASS,) * 4)
    expected, _ = python_position("world_shaper", prefix, zone_rules=python_rules)
    expected.zone_replacement_count = len(rules)
    for i, (rule, reference) in enumerate(zip(rules, python_rules)):
        expected.zone_replacements[i] = rule
        expected.zone_replacements[i].uses = -1 if reference.remaining_uses is None else reference.remaining_uses

    actual = PositionImage()
    position = dll.create(c.byref(root))
    assert position
    try:
        for rule in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        for action in prefix:
            assert dll.apply(position, Action(*action))
        dll.image(position, c.byref(actual))
        assert actual.replacement.decision == 14 and actual.replacement.actor == 0
        for card in (3, 4):
            assert dll.apply(position, Action(24, card, -1))
        dll.image(position, c.byref(actual))
        assert bytes(expected) == bytes(actual)
        assert [actual.cards[card].control_changed for card in (3, 4, 6)] == [0, 1, 1]
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(root) == bytes(actual)
    finally:
        dll.destroy(position)
    print("Shared entry replacement kept its order choice after the affected controller changed")


def check_move_batch_replacement(dll, case):
    z = ZoneType
    root, _ = python_position(case, ())
    if case == "world_shaper":
        source, actor = z.DECK, 0
        top = root.library_top[actor]
        second = root.cards[top].next_in_library
        third = root.cards[second].next_in_library
        assert min(top, second, third) >= 0
        selected = (top, second, third)
        prefix = (PASS,) * 6 + ((4, 2, CAPACITY + 1), PASS, PASS, (19, 2, -1))
    else:
        assert case == "bad_deal"
        source, actor = z.HAND, 1
        selected = (11, 12)
        prefix = (PASS, PASS, (1, 7, -1), PASS, PASS, (7, 11, -1), (7, 12, -1))
    rule = ZoneReplacement(ZONE[z.GRAVEYARD], ZONE[source], actor, 1, 4, source_zone=ZONE[source])
    python_rule = replace_zone("keep first card", source, z.GRAVEYARD, source, uses=1).bind()
    expected, _ = python_position(case, prefix, zone_rules=(python_rule,))
    expected.zone_replacement_count = 1
    expected.zone_replacements[0] = rule
    expected.zone_replacements[0].uses = python_rule.remaining_uses

    actual = PositionImage()
    position = dll.create(c.byref(root))
    assert position
    try:
        assert dll.install_zone_replacement(position, c.byref(rule))
        for choice in prefix:
            assert dll.apply(position, Action(*choice))
        dll.image(position, c.byref(actual))
        assert actual.replacement.decision == 14 and actual.replacement.actor == actor
        for card in selected[:-1]:
            assert dll.apply(position, Action(24, card, -1))
        dll.image(position, c.byref(actual))
        assert bytes(expected) == bytes(actual)
        first = selected[0]
        if source is z.DECK:
            assert actual.library_top[actor] == first
        assert actual.cards[first].zone == ZONE[source] and actual.cards[first].revision == root.cards[first].revision
        assert all(actual.cards[i].zone == ZONE[z.GRAVEYARD] for i in selected[1:])
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(root) == bytes(actual)
    finally:
        dll.destroy(position)
    print(f"{case}: simultaneous moves matched Python, including a canceled first move")


def check_zone_replacement(dll, *, keep_lethal=False):
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    cards = []
    for name, owner, zone in (
        ("Mountain", 0, ZoneType.BATTLEFIELD), ("Mountain", 0, ZoneType.BATTLEFIELD),
        ("Shock", 0, ZoneType.HAND), ("Shock", 0, ZoneType.HAND),
        ("Hallowed Priest", 1, ZoneType.BATTLEFIELD), ("Hallowed Priest", 1, ZoneType.BATTLEFIELD),
        ("Malakir Cullblade", 0, ZoneType.BATTLEFIELD),
    ):
        card = Card(CATALOG[name], state.players[owner])
        card.owner.add_card(card, zone)
        card.controlled_since = 0
        cards.append(card)
    controller.card_ids = state.card_ids = {id(card): index for index, card in enumerate(cards)}
    state.roster = len(cards)
    processor = ActionProcessor(ReferenceResolutionEngine(controller))
    root = project_position(state, cards, controller, True, 0)
    actual = PositionImage()
    position = dll.create(c.byref(root))
    assert position
    destination = ZoneType.BATTLEFIELD if keep_lethal else ZoneType.EXILE
    rule = ZoneReplacement(ZONE[ZoneType.GRAVEYARD], ZONE[destination], 1, 1, 4)
    python_rule = replace_zone(
        "redirect first death", ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD, destination,
        predicate=lambda s, effect, operation: operation.card.get_controller(s).idx == 1, uses=1,
    ).bind()
    state.replacement_rules = [python_rule]

    def step(*choices):
        controller.prefix = iter(choices)
        try:
            PriorityWindow(state, PriorityWindowContext(True), processor).run()
        except DecisionReached:
            pass
        else:
            raise AssertionError("Replacement test left the priority window")
        for action in choices:
            assert dll.apply(position, Action(*action))
        expected = project_position(state, cards, controller, True, 0)
        expected.zone_replacement_count = 1
        expected.zone_replacements[0] = ZoneReplacement(
            rule.requested, rule.destination, rule.controller, python_rule.remaining_uses, rule.priority)
        dll.image(position, c.byref(actual))
        assert bytes(expected) == bytes(actual), [
            (i, a, b) for i, (a, b) in enumerate(zip(bytes(expected), bytes(actual))) if a != b][:16]
        assert dll.hash(position) == dll.recompute_hash(position)

    try:
        assert dll.install_zone_replacement(position, c.byref(rule))
        step((1, 2, 4), PASS, PASS)
        first_zone = ZoneType.GRAVEYARD if keep_lethal else ZoneType.EXILE
        assert actual.cards[4].zone == ZONE[first_zone] and actual.stack_size == int(keep_lethal)
        assert actual.zone_replacements[0].uses == 0
        if keep_lethal:
            step(PASS, PASS)
        imported = dll.create(c.byref(actual))
        assert imported
        try:
            assert dll.hash(imported) == dll.hash(position)
        finally:
            dll.destroy(imported)
        step((1, 3, 5), PASS, PASS)
        assert actual.cards[5].zone == ZONE[ZoneType.GRAVEYARD] and actual.stack_size == 1
        step(PASS, PASS)
        assert actual.cards[6].plus_counters == 1 + int(keep_lethal)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(root) == bytes(actual) and dll.hash(position) == dll.recompute_hash(position)
    finally:
        dll.destroy(position)
    print("Canceled lethal move was retried as a state-based action" if keep_lethal else
          "Finite zone replacement, death triggers and undo matched Python")


def check_replacement_choices(dll, *, optional=False, accept_first=True):
    class ReplacementController(ScriptedController):
        def _validated_decision(self, request):
            if isinstance(request, ReplacementOrderRequest) and all(
                isinstance(op, MoveCardOperation) for op in request.candidates
            ):
                self.order = tuple(sorted(request.candidates, key=lambda op: self.card_ids[id(op.card)], reverse=True))
                assert request.player.idx == 1
                return DecisionResult(ReplacementOrderOption(self.order))
            if isinstance(request, ReplacementRequest):
                assert request.player.idx == 1 and self.card_ids[id(request.operation.card)] == 2
                return DecisionResult(ReplacementOption(next(effect for effect in request.candidates
                                                             if effect.definition.key == "return")))
            if isinstance(request, ReplacementAcceptanceRequest):
                assert optional and request.player.idx == 1 and request.effect.definition.key == "return"
                return DecisionResult(ReplacementAcceptanceOption(accept_first or self.card_ids[id(request.operation.card)] == 1))
            return super()._validated_decision(request)

    controller = ReplacementController(((1, 0, -1), PASS, PASS), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    state.players[0].mana_pool.add({ManaType.WHITE: 3, ManaType.BLUE: 1})
    cards = []
    for name, owner, zone in (
        ("Supreme Verdict", 0, ZoneType.HAND),
        ("Hallowed Priest", 1, ZoneType.BATTLEFIELD),
        ("Hallowed Priest", 1, ZoneType.BATTLEFIELD),
    ):
        card = Card(CATALOG[name], state.players[owner])
        card.owner.add_card(card, zone)
        card.controlled_since = 0
        cards.append(card)
    controller.card_ids = state.card_ids = {id(card): index for index, card in enumerate(cards)}
    state.roster = len(cards)
    rules = [(label, ZoneReplacement(ZONE[ZoneType.GRAVEYARD], ZONE[destination], 1, 1, 4, optional and label == "return"),
              replace_zone(label, ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD, destination, uses=1,
                           optional=optional and label == "return",
                           predicate=lambda s, effect, op: op.card.get_controller(s).idx == 1).bind())
             for label, destination in (("exile", ZoneType.EXILE), ("return", ZoneType.HAND))]
    state.replacement_rules = [effect for label, rule, effect in rules]
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    frame = PositionImage()
    processor = ActionProcessor(ReferenceResolutionEngine(controller))

    def options(p):
        count = dll.actions(p, None, 0)
        actions = (Action * count)()
        assert dll.actions(p, actions, count) == count
        return {action.key() for action in actions}

    def compare_resolved(p):
        expected = project_position(state, cards, controller, True, 0)
        expected.zone_replacement_count = len(rules)
        for index, (_, rule, effect) in enumerate(rules):
            expected.zone_replacements[index] = ZoneReplacement(
                rule.requested, rule.destination, rule.controller, effect.remaining_uses, rule.priority, rule.optional)
        dll.image(p, c.byref(frame))
        assert bytes(frame) == bytes(expected)
        assert dll.hash(p) == dll.recompute_hash(p)

    def resolve(p):
        assert dll.apply(p, Action(23, 2, 1))
        if optional:
            assert options(p) == {(25, 2, 1), (26, 2, 1)}
            dll.image(p, c.byref(frame))
            assert frame.replacement.decision == 15 and frame.replacement.selected_rule == 1
            assert dll.apply(p, Action(25 if accept_first else 26, 2, 1))
            if not accept_first:
                assert options(p) == {(25, 1, 1), (26, 1, 1)}
                assert dll.apply(p, Action(25, 1, 1))

    try:
        for _, rule, _ in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        for action in ((1, 0, -1), PASS, PASS):
            assert dll.apply(position, Action(*action))
        assert options(position) == {(24, 1, -1), (24, 2, -1)}
        dll.image(position, c.byref(frame))
        assert frame.replacement.actor == 1 and frame.replacement.decision == 14
        original_mark, original_hash = dll.mark(position), dll.hash(position)
        result = SearchResult()
        assert dll.search(position, 16, 4, c.byref(result)) and result.choice.key() in options(position)
        assert dll.mark(position) == original_mark and dll.hash(position) == original_hash
        assert dll.apply(position, Action(24, 2, -1))
        assert options(position) == {(23, 2, 0), (23, 2, 1)}
        assert not dll.apply(position, Action(23, 1, 1))
        dll.image(position, c.byref(frame))
        assert frame.replacement.choice_count == 1
        loaded = dll.create(c.byref(frame))
        assert loaded
        try:
            assert dll.hash(loaded) == dll.hash(position)
            resolve(loaded)
            window = PriorityWindow(state, PriorityWindowContext(True), processor)
            try:
                window.run()
            except DecisionReached:
                pass
            else:
                raise AssertionError("Replacement script left the priority window")
            assert cards[2 if accept_first else 1].zone == ZoneType.HAND
            assert cards[1 if accept_first else 2].zone == ZoneType.EXILE
            compare_resolved(loaded)
        finally:
            dll.destroy(loaded)
        resolve(position)
        compare_resolved(position)
        assert dll.undo(position, original_mark)
        assert dll.hash(position) == original_hash and options(position) == {(24, 1, -1), (24, 2, -1)}
    finally:
        dll.destroy(position)
    print(f"Replacement sequencing matched Python after search, import and undo ({optional=}, {accept_first=})")


def check_nonbattlefield_replacement(dll):
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    player = state.players[0]
    player.mana_pool.add({ManaType.BLACK: 3})
    card = Card(CATALOG["Sanitarium Skeleton"], player)
    player.add_card(card, ZoneType.GRAVEYARD)
    state.card_ids = controller.card_ids = {id(card): 0}
    state.roster = 1
    image = project_position(state, [card], controller, True, 0)
    position = dll.create(c.byref(image))
    assert position
    try:
        rule = ZoneReplacement(ZONE[ZoneType.HAND], ZONE[ZoneType.EXILE], 0, 1, 4,
                               source_zone=ZONE[ZoneType.GRAVEYARD])
        assert dll.install_zone_replacement(position, c.byref(rule))
        state.replacement_rules.append(replace_zone(
            "redirect return", ZoneType.GRAVEYARD, ZoneType.HAND, ZoneType.EXILE, uses=1,
        ).bind())
        root = PositionImage()
        dll.image(position, c.byref(root))
        mark, key = dll.mark(position), dll.hash(position)
        steps = ((14, 0, -1), PASS, PASS)
        controller.prefix = iter(steps)
        processor = ActionProcessor(ReferenceResolutionEngine(controller))
        try:
            PriorityWindow(state, PriorityWindowContext(True), processor).run()
        except DecisionReached:
            pass
        for step in steps:
            assert dll.apply(position, Action(*step))
        expected = project_position(state, [card], controller, True, 0)
        expected.zone_replacement_count = 1
        rule.uses = 0
        expected.zone_replacements[0] = rule
        actual = PositionImage()
        dll.image(position, c.byref(actual))
        assert card.zone is ZoneType.EXILE and bytes(expected) == bytes(actual)
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, mark)
        dll.image(position, c.byref(actual))
        assert bytes(root) == bytes(actual) and dll.hash(position) == key
    finally:
        dll.destroy(position)
    print("Sanitarium Skeleton's graveyard replacement matched Python")


def compare_choice_resolution(dll, position, root, state, cards, controller, selected, python_action):
    actual = PositionImage()
    before_hash = dll.hash(position)
    processor = ActionProcessor(ReferenceResolutionEngine(controller))
    assert all(result.success for result in processor.process(state, python_action))
    assert dll.apply(position, selected)
    expected = project_position(state, cards, controller, True, 0)
    assert expected.stack_size == 1
    expected.stack[0].ability = selected.ability
    dll.image(position, c.byref(actual))
    assert bytes(expected) == bytes(actual), (selected.key(), "cast")
    saved = dll.create(c.byref(actual))
    assert saved
    try:
        assert dll.hash(saved) == dll.hash(position) == dll.recompute_hash(position)
        for action in (Action(*PASS), Action(*PASS)):
            assert dll.apply(saved, action) and dll.apply(position, action)
        restored = PositionImage()
        dll.image(saved, c.byref(restored))
        dll.image(position, c.byref(actual))
        assert bytes(restored) == bytes(actual), (selected.key(), "import")
    finally:
        dll.destroy(saved)
    controller.prefix = iter((PASS, PASS))
    try:
        PriorityWindow(state, PriorityWindowContext(True), processor).run()
    except DecisionReached:
        pass
    expected = project_position(state, cards, controller, True, 0)
    assert bytes(expected) == bytes(actual), (selected.key(), "resolve")
    assert dll.undo(position, 0)
    dll.image(position, c.byref(actual))
    assert bytes(root) == bytes(actual) and dll.hash(position) == before_hash



def check_flexible_payments(dll):
    from game.game_actions.generation.command_action_builder import chosen_action

    cases = (
        ("Mutagenic Growth", {ManaType.GREEN: 1}, 20, {0, 1}, 0),
        ("Mutagenic Growth", {ManaType.GREEN: 1}, 20, {0, 1}, 1),
        ("Mutagenic Growth", {}, 20, {1}, 1),
        ("Mutagenic Growth", {}, 1, set(), None),
        ("Boros Recruit", {ManaType.RED: 1}, 20, {0}, 0),
        ("Boros Recruit", {ManaType.WHITE: 1}, 20, {1}, 1),
        ("Boros Recruit", {ManaType.RED: 1, ManaType.WHITE: 1}, 20, {0, 1}, None),
        ("Blaze", {ManaType.RED: 3}, 20, {0, 32, 64}, 0),
        ("Blaze", {ManaType.RED: 3}, 20, {0, 32, 64}, 64),
        ("Burst Lightning", {ManaType.RED: 1}, 20, {0}, 0),
        ("Burst Lightning", {ManaType.RED: 5}, 20, {0, 1}, 1),
    )
    for name, pool, health, offered, selection in cases:
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        player, opponent = state.players
        player.health = health
        player.mana_pool.add(pool)
        spell = Card(CATALOG[name], player)
        creature = Card(CATALOG["Sworn Guardian"], player)
        player.add_card(spell, ZoneType.HAND)
        player.add_card(creature, ZoneType.BATTLEFIELD)
        cards = [spell, creature]
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
        targets = (creature,) if name == "Mutagenic Growth" else () if name == "Boros Recruit" else (opponent,)
        target = 1 if name == "Mutagenic Growth" else -1 if name == "Boros Recruit" else CAPACITY + 1
        root = project_position(state, cards, controller, True, 0)
        actual = PositionImage()
        position = dll.create(c.byref(root))
        assert position
        try:
            count = dll.actions(position, None, 0)
            menu = (Action * count)()
            assert dll.actions(position, menu, count) == count
            assert {a.ability for a in menu if a.kind == 1 and a.target == target} == offered, name
            before_hash = dll.hash(position)
            for bad in (-1, 65536, 31, 3 * 32):
                assert not dll.apply(position, Action(1, 0, target, bad)), (name, bad)
            assert dll.hash(position) == before_hash and not dll.mark(position)
            if selection is None:
                continue

            definition = next(ability for ability in spell.definition.abilities
                              if ability.key.endswith(":kicked") == (name == "Burst Lightning" and selection == 1))
            life = 2 if name == "Mutagenic Growth" and selection == 1 else 0
            x = selection >> 5 if name == "Blaze" else 0
            action = chosen_action(definition.to_ability(spell, player), state, targets, x_value=x, life_payment=life)
            compare_choice_resolution(dll, position, root, state, cards, controller,
                                      Action(1, 0, target, selection), action)

            report = SearchResult()
            assert dll.search(position, 48, 3, c.byref(report)) and report.trajectories == 48
            assert report.choice.key() in {action.key() for action in menu}
            dll.image(position, c.byref(actual))
            assert bytes(root) == bytes(actual) and dll.hash(position) == before_hash
        finally:
            dll.destroy(position)
    print("Payment alternatives, X and kicker matched Python with import, search and undo")


def check_modal_and_activation_choices(dll):
    from game.game_actions.generation.command_action_builder import chosen_action

    def check(names, zones, pool, activation, variant, expected_choices):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        player = state.players[0]
        player.mana_pool.add(pool)
        cards = [Card(CATALOG[name], state.players[int(i != 0)]) for i, name in enumerate(names)]
        for card, zone in zip(cards, zones, strict=True):
            card.owner.add_card(card, zone)
            card.controlled_since = 0
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): i for i, card in enumerate(cards)}
        source = cards[0]
        root = project_position(state, cards, controller, True, 0)
        position = dll.create(c.byref(root))
        assert position
        try:
            kind = 14 if activation else 1
            count = dll.actions(position, None, 0)
            menu = (Action * count)()
            assert dll.actions(position, menu, count) == count
            actual = {(action.target, action.ability) for action in menu if action.kind == kind and action.card == 0}
            assert actual == expected_choices, (actual, expected_choices)
            definition = next(ability for ability in source.definition.abilities if ability.is_spell != activation)
            ability = definition.to_ability(source, player)
            if activation:
                target, key = -1, variant << 5
                python_action = chosen_action(ability, state, life_payment=2 * variant)
                assert not dll.apply(position, Action(kind, 0, target, 2 << 5))
            else:
                target, key = variant, variant << 16
                python_action = chosen_action(ability, state, (cards[target],), mode=variant)
                assert not dll.apply(position, Action(kind, 0, target, 0))
                assert not dll.apply(position, Action(kind, 0, 1 + target % 3, key))
            assert not dll.mark(position)
            compare_choice_resolution(dll, position, root, state, cards, controller,
                                      Action(kind, 0, target, key), python_action)
            result = SearchResult()
            assert dll.search(position, 48, 3, c.byref(result)) and result.trajectories == 48
            assert result.choice.key() in {action.key() for action in menu}
        finally:
            dll.destroy(position)

    for mode in (1, 2, 3):
        check(("Return to Nature", "Ornithopter", "Colossal Majesty", "Shock"),
              (ZoneType.HAND, ZoneType.BATTLEFIELD, ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD),
              {ManaType.GREEN: 2}, False, mode, {(1, 1 << 16), (2, 2 << 16), (3, 3 << 16)})
    for payment in (0, 1):
        check(("Moltensteel Dragon",), (ZoneType.BATTLEFIELD,), {ManaType.RED: 1},
              True, payment, {(-1, 0), (-1, 1 << 5)})
    check(("Moltensteel Dragon",), (ZoneType.BATTLEFIELD,), {}, True, 1, {(-1, 1 << 5)})
    print("Modal target sets and optional activation payments matched Python with import, search and undo")


def check_defined_cast_zones(dll):
    from game.game_actions.generation.command_action_builder import chosen_action

    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    player, opponent = state.players
    player.mana_pool.add({ManaType.BLUE: 4, ManaType.RED: 1})
    specs = (
        ("Misthollow Griffin", player, ZoneType.EXILE),
        ("Misthollow Griffin", player, ZoneType.GRAVEYARD),
        ("Shock", player, ZoneType.EXILE),
        ("Misthollow Griffin", opponent, ZoneType.EXILE),
    )
    cards = []
    for name, owner, zone in specs:
        card = Card(CATALOG[name], owner)
        owner.add_card(card, zone)
        cards.append(card)
    state.roster = len(cards)
    state.card_ids = controller.card_ids = {id(card): i for i, card in enumerate(cards)}
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    try:
        count = dll.actions(position, None, 0)
        menu = (Action * count)()
        assert dll.actions(position, menu, count) == count
        offered = {action.card for action in menu if action.kind == 1}
        request = PriorityDecisionRequest(state, player)
        python_offered = {controller.card_ids[id(action.source)] for action in request.option_space(POLICY)
                          if type(action) is AbilityAction and action.ability.is_spell}
        assert offered == python_offered == {0}
        assert not dll.apply(position, Action(1, 1, -1))
        assert not dll.apply(position, Action(1, 2, CAPACITY + 1))
        assert not dll.apply(position, Action(1, 3, -1))
        definition, = cards[0].definition.abilities
        action = chosen_action(definition.to_ability(cards[0], player), state)
        compare_choice_resolution(dll, position, root, state, cards, controller, Action(1, 0, -1), action)
    finally:
        dll.destroy(position)
    print("Printed casting permission from exile matched Python with import and undo")


def check_heuristic_prior(dll):
    root, _ = python_position("lethal_shock", ())
    position = dll.create(c.byref(root))
    assert position
    try:
        count = dll.action_priors(position, None, 0)
        rows = (ActionPrior * count)()
        assert dll.action_priors(position, rows, count) == count
        probabilities = {row.action.key(): row.probability for row in rows}
        assert abs(sum(probabilities.values()) - 1.0) < 1e-6
        assert min(probabilities.values()) > 0
        assert max(probabilities, key=probabilities.get) == (1, 1, CAPACITY + 1)
    finally:
        dll.destroy(position)
    print("Native heuristic prior normalized and preferred lethal Shock")


def check_damage_replacements(dll, *, creature=False):
    for first, optional, accept, damage in (("shield", False, True, 2), ("double", False, True, 3),
                                            ("shield", True, True, 2), ("shield", True, False, 4)):
        class DamageChoices(ScriptedController):
            def _validated_decision(self, request):
                if isinstance(request, ReplacementRequest):
                    assert request.player.idx == 1 and request.operation.amount == 2
                    assert request.operation.target is target
                    selected = next(effect for effect in request.candidates if effect.key == first)
                    return DecisionResult(ReplacementOption(selected))
                if isinstance(request, ReplacementAcceptanceRequest):
                    assert optional and request.player.idx == 1 and request.effect.key == "shield"
                    return DecisionResult(ReplacementAcceptanceOption(accept))
                return super()._validated_decision(request)

        actions = ((1, 1, 2 if creature else CAPACITY + 1), PASS, PASS)
        controller = DamageChoices(actions, 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        cards = [Card(CATALOG[name], state.players[0]) for name in ("Mountain", "Shock")]
        for card, zone in zip(cards, (ZoneType.BATTLEFIELD, ZoneType.HAND)):
            card.owner.add_card(card, zone)
        target = state.players[1]
        if creature:
            target = Card(CATALOG["Sworn Guardian"], state.players[1])
            target.owner.add_card(target, ZoneType.BATTLEFIELD)
            cards.append(target)
        target_revision = target.zone_revision if creature else None
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
        def matches_target(_state, _effect, operation):
            return operation.target is target and (not creature or target.zone_revision == target_revision)

        state.replacement_rules = [
            prevent_damage("shield", 1, total=True, uses=1, optional=optional, predicate=matches_target).bind(),
            damage_multiplier("double", 2, uses=1, predicate=matches_target).bind(),
        ]
        rules = (PlayerEventReplacement(1, 1, 1, 1, 1, 4, optional, 0),
                 PlayerEventReplacement(2, 1, 2, 1, -1, 4, False, 0))
        if creature:
            for rule in rules:
                rule.creature = 3
                rule.creature_revision = target_revision
        root = project_position(state, cards, controller, True, 0)
        position = dll.create(c.byref(root))
        assert position
        frame = PositionImage()
        try:
            for rule in rules:
                assert dll.install_player_replacement(position, c.byref(rule))
            for action in actions:
                assert dll.apply(position, Action(*action))
            dll.image(position, c.byref(frame))
            assert (frame.replacement.actor, frame.replacement.decision, frame.replacement.player_event,
                    frame.replacement.event_amount) == (1, 13, 1, 2)
            assert frame.replacement.damage_target == actions[0][2] + 1
            pending = bytes(frame)
            saved_mark, saved_key = dll.mark(position), dll.hash(position)
            result = SearchResult()
            assert dll.search(position, 16, 3, c.byref(result)) and result.choice.kind == 23
            assert dll.mark(position) == saved_mark and dll.hash(position) == saved_key
            chosen = 0 if first == "shield" else 1
            assert dll.apply(position, Action(23, 1, chosen))
            if optional:
                dll.image(position, c.byref(frame))
                assert frame.replacement.decision == 15 and frame.replacement.selected_rule == chosen
                restored = dll.create(c.byref(frame))
                assert restored
                try:
                    assert dll.apply(restored, Action(25 if accept else 26, 1, chosen))
                    assert dll.apply(position, Action(25 if accept else 26, 1, chosen))
                    loaded = PositionImage()
                    dll.image(restored, c.byref(loaded))
                    dll.image(position, c.byref(frame))
                    assert bytes(loaded) == bytes(frame)
                finally:
                    dll.destroy(restored)
            processor = ActionProcessor(ReferenceResolutionEngine(controller))
            try:
                PriorityWindow(state, PriorityWindowContext(True), processor).run()
            except DecisionReached:
                pass
            else:
                raise AssertionError("Damage script left the priority window")
            expected = project_position(state, cards, controller, True, 0)
            expected.player_replacement_count = len(rules)
            for i, (rule, reference) in enumerate(zip(rules, state.replacement_rules)):
                rule.uses = 0 if creature and target.zone_revision != target_revision else reference.remaining_uses
                rule.budget = -1 if reference.remaining_budget is None else reference.remaining_budget
                expected.player_replacements[i] = rule
            dll.image(position, c.byref(frame))
            if creature:
                expected_zone = ZoneType.BATTLEFIELD if damage < 3 else ZoneType.GRAVEYARD
                assert target.get_zone() == expected_zone and frame.life[1] == 20
            else:
                assert frame.life[1] == state.players[1].health == 20 - damage
            assert bytes(frame) == bytes(expected)
            assert dll.undo(position, saved_mark) and dll.hash(position) == saved_key
            dll.image(position, c.byref(frame))
            assert bytes(frame) == pending
        finally:
            dll.destroy(position)
    print(f"{'Creature' if creature else 'Player'} damage replacements matched the Python rules")


def check_damage_conditions(dll):
    for target_idx, relation, origin, maximum, expected_damage in (
        (1, 2, 2, 4, 3),  # Opposing spell. The multiplier makes the threshold applicable.
        (0, 1, 2, 4, 3),  # Self-inflicted spell.
        (0, 2, 2, 4, 4),  # Wrong controller relation.
        (1, 2, 1, 4, 4),  # A spell cast during combat is still noncombat damage.
        (1, 2, 2, 3, 4),  # The doubled hit is above the upper bound.
    ):
        class AcceptShield(ScriptedController):
            def _validated_decision(self, request):
                if isinstance(request, ReplacementAcceptanceRequest):
                    assert request.effect.key == "four_damage" and request.operation.amount == 4
                    assert request.player.idx == target_idx
                    return DecisionResult(ReplacementAcceptanceOption(True))
                return super()._validated_decision(request)

        controller = AcceptShield((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.DECLARE_BLOCKERS
        cards = [Card(CATALOG[name], state.players[0]) for name in ("Mountain", "Shock")]
        cards[0].owner.add_card(cards[0], ZoneType.BATTLEFIELD)
        cards[1].owner.add_card(cards[1], ZoneType.HAND)
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
        root = project_position(state, cards, controller, True, 0)
        position = dll.create(c.byref(root))
        assert position

        def match(_game, _effect, operation):
            outgoing = operation.context.controller
            right_controller = (outgoing is operation.target) == (relation == 1)
            return right_controller and operation.combat == (origin == 1) and 3 <= operation.amount <= maximum

        shield = prevent_damage("four_damage", 1, uses=1, optional=True, priority=1, predicate=match).bind()
        multiplier = damage_multiplier("double", 2, uses=1, priority=2).bind()
        state.replacement_rules = [shield, multiplier]
        narrow = PlayerEventReplacement(1, -1, 1, 1, -1, 1, 1, 0)
        narrow.condition = DamageCondition(3, maximum, origin, relation)
        double = PlayerEventReplacement(2, -1, 2, 1, -1, 2, 0, 0)
        try:
            assert dll.install_player_replacement(position, c.byref(narrow))
            assert dll.install_player_replacement(position, c.byref(double))
            for step in ((1, 1, CAPACITY + target_idx), PASS, PASS):
                assert dll.apply(position, Action(*step))
            frame = PositionImage()
            dll.image(position, c.byref(frame))
            if expected_damage == 3:
                mark, key = dll.mark(position), dll.hash(position)
                assert (frame.replacement.decision, frame.replacement.actor, frame.replacement.event_amount
                        ) == (15, target_idx, 4)
                restored = dll.create(c.byref(frame))
                assert restored
                try:
                    choice = Action(25, 1, 0)
                    assert dll.apply(restored, choice) and dll.apply(position, choice)
                    loaded = PositionImage()
                    dll.image(restored, c.byref(loaded))
                    saved = bytes(frame)
                    dll.image(position, c.byref(frame))
                    assert bytes(loaded) == bytes(frame)
                    assert dll.undo(position, mark) and dll.hash(position) == key
                    dll.image(position, c.byref(loaded))
                    assert bytes(loaded) == saved
                finally:
                    dll.destroy(restored)
            else:
                assert not frame.replacement.decision
            operation = DamagePlayerOperation(ResolutionContext(source=cards[1], controller=state.players[0]),
                                              state.players[target_idx], 2)
            assert ReferenceResolutionEngine(controller).resolve_simultaneous(state, (operation,)).success
            assert frame.life[target_idx] == state.players[target_idx].health == 20 - expected_damage
            assert frame.player_replacements[0].uses == shield.remaining_uses == int(expected_damage == 4)
            assert frame.player_replacements[1].uses == multiplier.remaining_uses == 0
        finally:
            dll.destroy(position)
    print("Damage bounds, origin and relative controller matched Python after each replacement")


def check_bound_replacements(dll):
    for scenario in ("owner", "new_controller", "left", "returned"):
        controller = ScriptedController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        cards = [Card(CATALOG[name], state.players[owner]) for name, owner in
                 (("Mountain", 0), ("Shock", 0), ("Sworn Guardian", 0), ("Nest Robber", 1))]
        for i, card in enumerate(cards):
            card.owner.add_card(card, ZoneType.HAND if i == 1 else ZoneType.BATTLEFIELD)
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): i for i, card in enumerate(cards)}
        provider, victim = cards[2:]
        initial = project_position(state, cards, controller, True, 0)
        position = dll.create(c.byref(initial))
        assert position
        binding = ReplacementSource(3, provider.zone_revision, 1 << ZONE[ZoneType.BATTLEFIELD])
        damage_rule = PlayerEventReplacement(1, -2, 1, -1, -1, 4, 0, 0, 0, 0, binding)
        zone_rule = ZoneReplacement(ZONE[ZoneType.GRAVEYARD], ZONE[ZoneType.EXILE], -2, -1, 4, 0, binding)

        def matching_controller(game, effect, operation):
            return operation.target is effect.source.get_controller(game)

        def matching_permanent(game, effect, operation):
            return operation.card.get_controller(game) is effect.source.get_controller(game)

        state.replacement_rules = [
            prevent_damage("bound_shield", 1, predicate=matching_controller).bind(provider),
            replace_zone("bound_exile", ZoneType.BATTLEFIELD, ZoneType.GRAVEYARD, ZoneType.EXILE,
                         predicate=matching_permanent).bind(provider),
        ]
        engine = ReferenceResolutionEngine(controller)
        try:
            assert dll.install_player_replacement(position, c.byref(damage_rule))
            assert dll.install_zone_replacement(position, c.byref(zone_rule))
            if scenario != "owner":
                assert dll.change_control(position, 2, 1)
                provider.set_controller(state.players[1])
            if scenario in ("left", "returned"):
                move = MoveCardOperation(ResolutionContext(controller=state.players[1]), provider, ZoneType.EXILE)
                assert engine.resolve_simultaneous(state, (move,)).success
                assert dll.move_card(position, 2, ZONE[ZoneType.EXILE])
            if scenario == "returned":
                assert not dll.install_zone_replacement(position, c.byref(zone_rule))
                entry = BattlefieldEntry(1, 0, 0)
                assert dll.enter_battlefield(position, 2, c.byref(entry))
                move = MoveCardOperation(ResolutionContext(controller=state.players[1]), provider, ZoneType.BATTLEFIELD)
                move.entry_controller = state.players[1]
                assert engine.resolve_simultaneous(state, (move,)).success
                assert not dll.install_player_replacement(position, c.byref(damage_rule))

            before = PositionImage()
            after = PositionImage()
            dll.image(position, c.byref(before))
            mark, key = dll.mark(position), dll.hash(position)
            for step in ((1, 1, CAPACITY + 1), PASS, PASS):
                assert dll.apply(position, Action(*step))
            assert dll.move_card(position, 3, ZONE[ZoneType.GRAVEYARD])
            damage = DamagePlayerOperation(ResolutionContext(source=cards[1], controller=state.players[0]), state.players[1], 2)
            move = MoveCardOperation(ResolutionContext(controller=state.players[0]), victim, ZoneType.GRAVEYARD)
            assert engine.resolve_simultaneous(state, (damage,)).success
            assert engine.resolve_simultaneous(state, (move,)).success
            dll.image(position, c.byref(after))
            enabled = scenario == "new_controller"
            assert after.life[1] == state.players[1].health == 18 + enabled
            assert after.cards[3].zone == ZONE[victim.get_zone()] == ZONE[ZoneType.EXILE if enabled else ZoneType.GRAVEYARD]
            assert dll.undo(position, mark) and dll.hash(position) == key
            dll.image(position, c.byref(after))
            assert bytes(after) == bytes(before)
            restored = dll.create(c.byref(before))
            assert restored
            dll.destroy(restored)
        finally:
            dll.destroy(position)
    print("Bound damage and zone replacements followed the provider's control and zone revision in both engines")



def check_draw_replacement_program(dll):
    from game.cards.starter_support import LoseLifeOperation

    z = ZoneType
    for initial_hand, exile_first, expected_life, expected_draws in (
        (False, False, 19, 2), (False, True, 19, 1), (True, False, 20, 1),
    ):
        controller = ScriptedController((PASS, PASS), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 2
        state.turn.phase = TurnPhase.UPKEEP
        first = state.players[0]
        cards = [Card(CATALOG["Island"], first) for _ in range(4)]
        for index, card in enumerate(cards):
            first.add_card(card, z.HAND if initial_hand and index == 0 else z.DECK)
        controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
        state.roster = len(cards)
        effect = ReplacementEffectDefinition(
            "empty-hand draw", lambda s, e, op: isinstance(op, DrawCardOperation) and not op.context.controller.hand,
            lambda s, e, op: (DrawCardOperation(op.context), DrawCardOperation(op.context),
                              LoseLifeOperation(op.context, op.context.controller, 1)),
            priority=3,
        ).bind()
        state.replacement_rules = [effect]
        root = project_position(state, cards, controller, True, 0)
        root.event_programs = 1
        position = dll.create(c.byref(root))
        assert position
        try:
            program = (EventInstruction * 4)(
                EventInstruction(1, 21, 0), EventInstruction(23),
                EventInstruction(25, 0, 2), EventInstruction(26, 0, -1),
            )
            rule = PlayerEventReplacement(4, 0, 0, -1, -1, 3, 0, 0)
            assert dll.install_player_program(position, c.byref(rule), program, len(program))
            if exile_first:
                state.replacement_rules.append(ReplacementEffectDefinition(
                    "draw-exile", lambda s, e, op: isinstance(op, DrawCardOperation) and bool(first.deck),
                    lambda s, e, op: (MoveCardOperation(op.context, next(reversed(first.deck.values())), z.EXILE),),
                    uses=1,
                ).bind())
                redirect = PlayerEventReplacement(3, 0, 0, 1, -1, 4, 0, 0)
                assert dll.install_player_replacement(position, c.byref(redirect))
            before, actual = PositionImage(), PositionImage()
            dll.image(position, c.byref(before))
            mark = dll.mark(position)
            for action in (PASS, PASS):
                assert dll.apply(position, Action(*action))
            engine = ReferenceResolutionEngine(controller)
            try:
                GameLoop(None, ActionProcessor(engine)).run(state)
            except DecisionReached:
                pass
            dll.image(position, c.byref(actual))
            assert actual.life[0] == first.health == expected_life
            assert len(first.hand) == expected_draws + initial_hand
            assert [row.zone for row in actual.cards[:len(cards)]] == [ZONE[card.zone] for card in cards]
            assert dll.hash(position) == dll.recompute_hash(position)
            assert dll.undo(position, mark)
            dll.image(position, c.byref(actual))
            assert bytes(actual) == bytes(before)
        finally:
            dll.destroy(position)
    print("Draw program matched Python with an empty hand, a nonempty hand and a descendant replacement")


def check_draw_replacement(dll, *, cancel_move=False):
    class DrawChoices(ScriptedController):
        def _validated_decision(self, request):
            if isinstance(request, ReplacementAcceptanceRequest):
                assert request.player.idx == 0 and isinstance(request.operation, DrawCardOperation)
                return DecisionResult(ReplacementAcceptanceOption(True))
            return super()._validated_decision(request)

    controller = DrawChoices((PASS, PASS), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 2
    state.turn.phase = TurnPhase.UPKEEP
    card = Card(CATALOG["Island"], state.players[0])
    card.owner.add_card(card, ZoneType.DECK)
    state.roster = 1
    state.card_ids = controller.card_ids = {id(card): 0}
    effect = ReplacementEffectDefinition("draw-exile", lambda s, e, op: isinstance(op, DrawCardOperation)
        and bool(op.context.controller.deck), lambda s, e, op: (MoveCardOperation(
            op.context, next(reversed(op.context.controller.deck.values())), ZoneType.EXILE),), uses=1, optional=True).bind()
    state.replacement_rules = [effect]
    root = project_position(state, [card], controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    rule = PlayerEventReplacement(3, 0, 0, 1, -1, 4, 1, 0)
    try:
        if cancel_move:
            zone_rule = ZoneReplacement(ZONE[ZoneType.EXILE], ZONE[ZoneType.DECK], 0, 1, 4,
                                        source_zone=ZONE[ZoneType.DECK])
            keep_top = replace_zone("keep top card", ZoneType.DECK, ZoneType.EXILE, ZoneType.DECK, uses=1).bind()
            state.replacement_rules.append(keep_top)
            assert dll.install_zone_replacement(position, c.byref(zone_rule))
        assert dll.install_player_replacement(position, c.byref(rule))
        assert dll.apply(position, Action(*PASS)) and dll.apply(position, Action(*PASS))
        frame = PositionImage()
        dll.image(position, c.byref(frame))
        assert (frame.replacement.actor, frame.replacement.decision, frame.replacement.player_event,
                frame.replacement.card, frame.replacement.event_amount) == (0, 15, 2, -1, 0)
        pending = dll.create(c.byref(frame))
        assert pending
        try:
            assert dll.apply(pending, Action(26, -1, 0))
            declined = PositionImage()
            dll.image(pending, c.byref(declined))
            assert declined.cards[0].zone == ZONE[ZoneType.HAND] and declined.player_replacements[0].uses == 1
        finally:
            dll.destroy(pending)
        assert dll.apply(position, Action(25, -1, 0))
        engine = ReferenceResolutionEngine(controller)
        try:
            GameLoop(None, ActionProcessor(engine)).run(state)
        except DecisionReached:
            pass
        else:
            raise AssertionError("Draw script missed the next priority window")
        expected = project_position(state, [card], controller, True, 0)
        expected.player_replacement_count = 1
        rule.uses = effect.remaining_uses
        expected.player_replacements[0] = rule
        dll.image(position, c.byref(frame))
        if cancel_move:
            expected.zone_replacement_count = 1
            zone_rule.uses = keep_top.remaining_uses
            expected.zone_replacements[0] = zone_rule
            assert frame.library_top[0] == 0 and frame.cards[0].revision == root.cards[0].revision
        assert card.zone is (ZoneType.DECK if cancel_move else ZoneType.EXILE) and bytes(frame) == bytes(expected)
        assert not any(event.key == "card_drawn" for event in engine._event_bus.emitted_events)
    finally:
        dll.destroy(position)
    print("Draw-to-move chain matched Python" if cancel_move else "Optional draw replacement matched Python")


def check_combat_damage_replacement(dll):
    for first in (0, 1):
        class CombatChoices(ScriptedController):
            def _validated_decision(self, request):
                if isinstance(request, ReplacementOrderRequest):
                    assert request.player.idx == 1 and all(isinstance(op, DamagePlayerOperation)
                                                          for op in request.candidates)
                    ordered = tuple(sorted(request.candidates, key=lambda op: self.card_ids[id(op.context.source)] != first))
                    return DecisionResult(ReplacementOrderOption(ordered))
                return super()._validated_decision(request)

        controller = CombatChoices((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 2
        state.turn.phase = TurnPhase.DECLARE_BLOCKERS
        cards = [Card(CATALOG[name], state.players[0]) for name in ("Charmed Stray", "Serra Angel")]
        for card in cards:
            card.owner.add_card(card, ZoneType.BATTLEFIELD)
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
        cards[0].is_tapped = True
        root = project_position(state, cards, controller, True, 0)
        root.had_attackers = 1
        for i in range(2):
            root.cards[i].combat_flags = 1
        position = dll.create(c.byref(root))
        assert position
        shield = prevent_damage("shared", 1, total=True).bind()
        state.replacement_rules = [shield]
        native_shield = PlayerEventReplacement(1, 1, 1, -1, 1, 4, 0, 0)
        try:
            assert dll.install_player_replacement(position, c.byref(native_shield))
            assert dll.apply(position, Action(*PASS)) and dll.apply(position, Action(*PASS))
            assert dll.apply(position, Action(27, first, CAPACITY + 1))
            after = PositionImage()
            dll.image(position, c.byref(after))
            operations = [DamagePlayerOperation(ResolutionContext(source=card, controller=card.owner),
                                                state.players[1], card.get_power(state)) for card in cards]
            for operation in operations:
                operation.combat = True
            ReferenceResolutionEngine(controller).resolve_simultaneous(state, operations)
            assert list(after.life) == [player.health for player in state.players] == [20 + first, 16]
            assert after.player_replacements[0].budget == shield.remaining_budget == 0
        finally:
            dll.destroy(position)
    print("Shared combat prevention respected affected-player order and lifelink in both engines")


def check_creature_combat_replacement(dll):
    for first, origin, relation in ((1, 1, 2), (2, 1, 2), (1, 2, 2), (1, 1, 1)):
        class CombatChoices(ScriptedController):
            def _validated_decision(self, request):
                if isinstance(request, ReplacementOrderRequest):
                    ordered = tuple(sorted(request.candidates, key=lambda op: op.context.source is not cards[first]))
                    return DecisionResult(ReplacementOrderOption(ordered))
                return super()._validated_decision(request)

        controller = CombatChoices((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 2
        state.turn.phase = TurnPhase.DECLARE_BLOCKERS
        cards = [Card(CATALOG[name], state.players[owner]) for name, owner in
                 (("Sentinel Spider", 0), ("Charmed Stray", 1), ("Typhoid Rats", 1))]
        for card in cards:
            card.owner.add_card(card, ZoneType.BATTLEFIELD)
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): index for index, card in enumerate(cards)}
        root = project_position(state, cards, controller, True, 0)
        root.had_attackers = 1
        root.cards[0].combat_flags = 3
        for row in root.cards[1:3]:
            row.blocking_card = 1
        position = dll.create(c.byref(root))
        assert position
        def matches_spider(game, _effect, operation):
            return (operation.target is cards[0] and operation.amount == 1 and operation.combat == (origin == 1)
                    and (operation.context.controller is cards[0].get_controller(game)) == (relation == 1))

        applies = origin == 1 and relation == 2
        shield = prevent_damage("spider_only", 1, total=True, predicate=matches_spider).bind()
        state.replacement_rules = [shield]
        native_shield = PlayerEventReplacement(1, -1, 1, -1, 1, 4, 0, 0, 1, cards[0].zone_revision)
        native_shield.condition = DamageCondition(1, 1, origin, relation)
        try:
            assert dll.install_player_replacement(position, c.byref(native_shield))
            assert dll.apply(position, Action(*PASS)) and dll.apply(position, Action(*PASS))
            assert dll.apply(position, Action(6, 1, 1))
            boundary = PositionImage()
            dll.image(position, c.byref(boundary))
            after = boundary
            if applies:
                assert (boundary.replacement.decision, boundary.replacement.actor, boundary.replacement.damage_target
                        ) == (16, 0, 1)
                assert not dll.apply(position, Action(27, first, CAPACITY))
                restored = dll.create(c.byref(boundary))
                assert restored
                mark, key = dll.mark(position), dll.hash(position)
                after = PositionImage()
                loaded = PositionImage()
                try:
                    assert dll.apply(position, Action(27, first, 0))
                    assert dll.apply(restored, Action(27, first, 0))
                    dll.image(position, c.byref(after))
                    dll.image(restored, c.byref(loaded))
                    assert bytes(after) == bytes(loaded)
                finally:
                    dll.destroy(restored)
                assert dll.undo(position, mark) and dll.hash(position) == key
                dll.image(position, c.byref(loaded))
                assert bytes(boundary) == bytes(loaded)
            else:
                assert not boundary.replacement.decision
            operations = [
                DamageCreatureOperation(ResolutionContext(source=cards[source], controller=cards[source].owner),
                                        cards[target], amount)
                for source, target, amount in ((1, 0, 1), (2, 0, 1), (0, 1, 1), (0, 2, 3))
            ]
            for operation in operations:
                operation.combat = True
            ReferenceResolutionEngine(controller).resolve_simultaneous(state, operations)
            expected = project_position(state, cards, controller, True, 0)
            assert [row.zone for row in after.cards[:3]] == [row.zone for row in expected.cards[:3]]
            assert [row.damage for row in after.cards[:3]] == [row.damage for row in expected.cards[:3]]
            assert list(after.life) == [player.health for player in state.players] == [20, 19 + first if applies else 21]
            assert after.player_replacements[0].budget == shield.remaining_budget == int(not applies)
        finally:
            dll.destroy(position)
    print("Creature combat prevention, affected-player order, deathtouch and lifelink matched Python")


def check_shared_damage_budget(dll):
    for case, first, scope in (
        ("trample", 0, 2), ("trample", 1, 2), ("trample", 0, 1),
        ("opposite_controllers", None, 1), ("group", 1, 1), ("group", 2, 1),
        ("fight", None, 1), ("fight_same_controller", 0, 1), ("fight_same_controller", 1, 1),
    ):
        fight = case.startswith("fight")

        class ChoosePackets(ScriptedController):
            def _validated_decision(self, request):
                if isinstance(request, ReplacementOrderRequest):
                    target = state.players[1] if case == "trample" and first == 0 else (
                        cards[first] if first is not None else None)
                    ordered = sorted(request.candidates, key=lambda op: op.target is not target)
                    return DecisionResult(ReplacementOrderOption(tuple(ordered)))
                return super()._validated_decision(request)

        controller = ChoosePackets((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN if fight else (
            TurnPhase.BEGIN_COMBAT if case == "group" else TurnPhase.DECLARE_BLOCKERS)
        names = {
            "trample": ("Rampaging Brontodon", "Sworn Guardian"),
            "opposite_controllers": ("Charmed Stray", "Typhoid Rats"),
            "group": ("Siege Dragon", "Nest Robber", "Nest Robber"),
            "fight": ("Affectionate Indrik", "Charmed Stray"),
            "fight_same_controller": ("Affectionate Indrik", "Charmed Stray"),
        }[case]
        cards = [Card(CATALOG[name], state.players[int(i != 0)]) for i, name in enumerate(names)]
        for card in cards:
            card.owner.add_card(card, ZoneType.EXILE if fight and card is cards[0] else ZoneType.BATTLEFIELD)
            card.controlled_since = 0
        state.roster = len(cards)
        state.card_ids = controller.card_ids = {id(card): i for i, card in enumerate(cards)}
        root = project_position(state, cards, controller, True, 0)
        if case in ("trample", "opposite_controllers"):
            root.had_attackers = 1
            root.cards[0].combat_flags = 3
            root.cards[1].blocking_card = 1
        position = dll.create(c.byref(root))
        assert position
        amount = {"trample": 3, "group": 2}.get(case, 1)
        rule = PlayerEventReplacement(1, -1, amount, -1, amount, 4, 0, 0)
        rule.damage_targets = scope

        def matches(_game, _effect, operation):
            return scope == 2 or isinstance(operation, DamageCreatureOperation)

        shield = prevent_damage("shared", amount, total=True, predicate=matches).bind()
        state.replacement_rules = [shield]
        try:
            assert dll.install_player_replacement(position, c.byref(rule))
            if fight:
                assert dll.move_card(position, 0, ZONE[ZoneType.BATTLEFIELD])
                assert dll.apply(position, Action(21, 0, 1))
                cards[0].owner.move_card(cards[0], ZoneType.BATTLEFIELD, state)
                if case == "fight_same_controller":
                    assert dll.change_control(position, 0, 1)
                    cards[0].set_controller(state.players[1])
            prefix = {
                "trample": (PASS, PASS, (6, 1, 3)),
                "opposite_controllers": (PASS, PASS),
                "group": (PASS, PASS, (4, 0, CAPACITY + 1), PASS, PASS),
            }.get(case, (PASS, PASS, (19, 0, -1)))
            for step in prefix:
                assert dll.apply(position, Action(*step)), (case, first, step)
            frame = PositionImage()
            dll.image(position, c.byref(frame))
            if first is not None:
                assert frame.replacement.decision == 16 and frame.replacement.actor == 1, case
                assert frame.replacement.damage_target == 0
                assert frame.replacement.other_damage_source == (2 if fight else 0)
                target_idx = CAPACITY + 1 if case == "trample" and first == 0 else first
                options = (Action * 2)()
                assert dll.actions(position, options, len(options)) == 2
                expected_options = {
                    "trample": {(0, CAPACITY + 1, 0), (1, 1, 0)},
                    "group": {(1, 1, 0), (2, 2, 0)},
                    "fight_same_controller": {(0, 0, 1), (1, 1, 0)},
                }[case]
                assert {(a.card, a.target, a.second_target) for a in options} == expected_options
                restored = dll.create(c.byref(frame))
                assert restored
                mark, key = dll.mark(position), dll.hash(position)
                saved = bytes(frame)
                try:
                    source_idx = 1 if fight and first == 0 else 0
                    choose = Action(28, first, target_idx, 0, source_idx)
                    assert not dll.apply(position, Action(28, first, target_idx, 0, 1 - source_idx))
                    assert dll.apply(position, choose) and dll.apply(restored, choose)
                    dll.image(position, c.byref(frame))
                    loaded = PositionImage()
                    dll.image(restored, c.byref(loaded))
                    assert bytes(loaded) == bytes(frame)
                    assert dll.undo(position, mark) and dll.hash(position) == key
                    dll.image(position, c.byref(loaded))
                    assert bytes(loaded) == saved
                finally:
                    dll.destroy(restored)
            else:
                assert not frame.replacement.decision

            def hit(source, target, points, kind=DamageCreatureOperation):
                context = ResolutionContext(source=cards[source], controller=cards[source].get_controller(state))
                operation = kind(context, target, points)
                operation.combat = case in ("trample", "opposite_controllers")
                return operation

            if case == "trample":
                ops = (hit(0, cards[1], 3), hit(0, state.players[1], 4, DamagePlayerOperation), hit(1, cards[0], 1))
            elif case == "opposite_controllers":
                ops = (hit(0, cards[1], 1), hit(1, cards[0], 1))
            elif fight:
                ops = (hit(0, cards[1], cards[0].get_power(state)), hit(1, cards[0], cards[1].get_power(state)))
            else:
                ops = (hit(0, cards[1], 2), hit(0, cards[2], 2))
            assert ReferenceResolutionEngine(controller).resolve_simultaneous(state, ops).success
            expected = project_position(state, cards, controller, True, 0)
            assert [row.zone for row in frame.cards[:len(cards)]] == [row.zone for row in expected.cards[:len(cards)]], case
            assert [row.damage for row in frame.cards[:len(cards)]] == [row.damage for row in expected.cards[:len(cards)]], case
            assert list(frame.life) == [player.health for player in state.players], case
            assert frame.player_replacements[0].budget == shield.remaining_budget == 0
        finally:
            dll.destroy(position)
    print("Shared budgets across recipients, trample, APNAP, fight and noncombat groups matched Python")


def check_event_program(dll):
    from copy import copy

    z = ZoneType
    prefix = ((1, 0, CAPACITY + 1), PASS, PASS)
    controller = ScriptedController(prefix, 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    spell = Card(CATALOG["Shock"], first)
    first.add_card(spell, z.HAND)
    first.mana_pool.add({ManaType.RED: 1})
    state.roster = 1
    controller.card_ids = state.card_ids = {id(spell): 0}
    root = project_position(state, [spell], controller, True, 0)
    root.event_programs = 1
    position = dll.create(c.byref(root))
    assert position

    def matches(state, effect, op):
        return isinstance(op, DamagePlayerOperation) and (op.amount >= 2 or op.target is second) and state.turn.number != 1

    def transform(state, effect, op):
        changed = copy(op)
        changed.amount = changed.amount * 3 - 1
        return (changed,)

    state.replacement_rules = [
        ReplacementEffectDefinition("program", matches, transform, priority=2, uses=1).bind(),
        damage_multiplier("subsequent answer", 2, predicate=lambda s, e, op: op.amount >= 5, uses=1).bind(),
    ]
    # Test a program longer than the former per-rule limit with relevant event and board checks.
    comparisons = ((2, 0, 2), (1, 13, 1), (7, 0, 0), (1, 11, 1), (5, 0, 0), (6, 0, 0))
    for field, value in ((1, 1), (8, 0), (9, 20), (10, 20), (12, 4), (15, KIND["Shock"])):
        comparisons += ((1, field, value), (6, 0, 0))
    code = (*comparisons, (13, 0, 3), (1, 0, 6), (24, 0, 1), (17, 0, -1),
            (1, 0, 7), (24, 0, 1), (16, 0, 9))
    program = (EventInstruction * len(code))(*(EventInstruction(*step) for step in code))
    program_rule = PlayerEventReplacement(2, 1, 3, 1, -1, 2)
    next_rule = PlayerEventReplacement(2, 1, 2, 1, -1, 4, condition=DamageCondition(minimum=5))
    try:
        invalid_code = (EventInstruction * 1)(EventInstruction(6))
        assert not dll.install_player_program(position, c.byref(program_rule), invalid_code, len(invalid_code))
        assert dll.mark(position) == 0
        assert dll.install_player_program(position, c.byref(program_rule), program, len(program))
        assert dll.install_player_replacement(position, c.byref(next_rule))
        for action in prefix:
            assert dll.apply(position, Action(*action))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(ReferenceResolutionEngine(controller))).run()
        except DecisionReached:
            pass
        actual = PositionImage()
        dll.image(position, c.byref(actual))
        expected = project_position(state, [spell], controller, True, 0)
        expected.player_replacement_count = 2
        expected.event_programs = 1
        expected.event_code_count = len(program)
        for i, instruction in enumerate(program):
            expected.event_code[i] = instruction
        program_rule.program.size = len(program)
        for i, rule in enumerate((program_rule, next_rule)):
            rule.uses = state.replacement_rules[i].remaining_uses
            expected.player_replacements[i] = rule
        assert actual.life[1] == second.health == 10
        assert bytes(actual) == bytes(expected)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(root)
    finally:
        dll.destroy(position)
    print("A 25-instruction event program with guarded damage changes matched Python")


def check_copy_entry(dll):
    from game.game_actions.resolution.entry_replacements import enters_as_copy, enters_tapped

    z = ZoneType
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first = state.players[0]
    cards = [Card(CATALOG[name], first) for name in ("Plains", "Elvish Visionary", "Island", "Mountain")]
    for card, zone in zip(cards, (z.EXILE, z.BATTLEFIELD, z.DECK, z.BATTLEFIELD), strict=True):
        first.add_card(card, zone)
    cards[1].state.counters[CounterType.PLUS_ONE] = 3
    state.roster = len(cards)
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    root = project_position(state, cards, controller, True, 0)
    root.copy_entries = 1
    entering, template, drawn, _ = cards
    original = entering.definition
    engine = ReferenceResolutionEngine(controller)

    def creatures_only(state, effect, op):
        projected, view = op.entry_characteristics(state)
        return CardType.CREATURE in projected.get_types(view)

    state.replacement_rules = [
        enters_as_copy("copy", lambda *_: template, uses=1).bind(entering),
        enters_tapped("creature enters tapped", self_only=False, predicate=creatures_only, uses=1).bind(),
    ]
    battlefield, graveyard, exile = (ZONE[zone] for zone in (z.BATTLEFIELD, z.GRAVEYARD, z.EXILE))
    rules = (
        ZoneReplacement(battlefield, 0, 0, 1, 1, provider=ReplacementSource(1, root.cards[0].revision, 1 << exile),
                        source_zone=exile, transform=4, entry_condition=EntryCondition(self_only=1)),
        ZoneReplacement(battlefield, 0, 0, 1, 4, source_zone=exile, transform=1,
                        entry_condition=EntryCondition(required_types=1)),
    )
    position = dll.create(c.byref(root))
    assert position
    actual = PositionImage()
    try:
        for rule in rules:
            assert dll.install_zone_replacement(position, c.byref(rule))
        mark, key = dll.mark(position), dll.hash(position)
        assert dll.move_card(position, 0, battlefield)
        dll.image(position, c.byref(actual))
        assert actual.replacement.decision == 18 and not actual.cards[0].copied_kind
        pending = dll.create(c.byref(actual))
        assert pending
        try:
            assert dll.apply(position, Action(30, 0, 1)) and dll.apply(pending, Action(30, 0, 1))
            restored = PositionImage()
            dll.image(position, c.byref(actual))
            dll.image(pending, c.byref(restored))
            assert bytes(actual) == bytes(restored)
        finally:
            dll.destroy(pending)
        assert engine.resolve_simultaneous(state, (
            MoveCardOperation(ResolutionContext(controller=first), entering, z.BATTLEFIELD),
        )).success
        dll.image(position, c.byref(actual))
        assert entering.definition is template.definition and entering.is_tapped
        assert actual.cards[0].kind == KIND["Plains"] and actual.cards[0].copied_kind == KIND["Elvish Visionary"]
        assert actual.cards[0].tapped and actual.cards[0].plus_counters == 0
        assert dll.permanent_types(position, 0) == 1
        assert actual.stack[0].source_facts.kind == KIND["Elvish Visionary"]
        with_copy = dll.create(c.byref(actual))
        assert with_copy
        dll.destroy(with_copy)

        # The trigger must still draw after its source has returned to its original definition.
        assert dll.move_card(position, 0, graveyard)
        assert engine.resolve_simultaneous(state, (
            MoveCardOperation(ResolutionContext(controller=first), entering, z.GRAVEYARD),
        )).success
        assert entering.definition is original
        dll.image(position, c.byref(actual))
        assert actual.cards[0].copied_kind == 0
        suspended = dll.create(c.byref(actual))
        assert suspended
        try:
            for action in (PASS, PASS):
                assert dll.apply(position, Action(*action)) and dll.apply(suspended, Action(*action))
            dll.image(position, c.byref(actual))
            loaded = PositionImage()
            dll.image(suspended, c.byref(loaded))
            assert bytes(actual) == bytes(loaded)
        finally:
            dll.destroy(suspended)
        controller.prefix = iter((PASS, PASS))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        assert drawn.zone is z.HAND and actual.cards[2].zone == ZONE[z.HAND]
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, mark) and dll.hash(position) == key
    finally:
        dll.destroy(position)
    print("Copy entry, follow-on replacement and trigger after losing the copied definition matched Python")


def check_aura_copy_entry(dll):
    from game.game_actions.resolution.entry_replacements import enters_as_copy
    from game.rules.permanents import AttachOperation

    z = ZoneType
    battlefield, graveyard, exile = (ZONE[zone] for zone in (z.BATTLEFIELD, z.GRAVEYARD, z.EXILE))
    from game.game_actions.generation.decision_abstraction.options import AbilityResolutionOption

    class AuraController(ScriptedController):
        def _decide(self, request):
            if isinstance(request, AbilityResolutionRequest) and request.kind == "attach_aura":
                assert len(request.candidates) == 2
                return DecisionResult(AbilityResolutionOption((cards[3],)))
            return super()._decide(request)

    for attached in (False, True):
        controller = AuraController((), 0)
        state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
        state.turn.number = 3
        state.turn.phase = TurnPhase.PRECOMBAT_MAIN
        first = state.players[0]
        incoming = "Waterknot" if attached else "Plains"
        cards = [Card(CATALOG[name], first) for name in (incoming, "Pacifism", "Serra Angel", "Sworn Guardian")]
        entrant, template, enchanted, alternate = cards
        for card, zone in zip(cards, (z.EXILE, z.BATTLEFIELD, z.BATTLEFIELD, z.BATTLEFIELD), strict=True):
            first.add_card(card, zone)
        template.attach(enchanted, state)
        host = enchanted if attached else alternate
        host_index = cards.index(host)
        state.roster = len(cards)
        controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
        root = project_position(state, cards, controller, True, 0)
        root.copy_entries = root.event_programs = 1
        state.replacement_rules = [enters_as_copy("copy Aura", lambda *_: template, uses=1).bind(entrant)]
        rule = ZoneReplacement(battlefield, 0, 0, 1, 2, source_zone=exile, transform=4,
                               amount=2, provider=ReplacementSource(1, root.cards[0].revision, 1 << exile),
                               entry_condition=EntryCondition(self_only=1))
        instructions = [EventInstruction(21, 0, 2)]
        if attached:
            instructions.append(EventInstruction(22, 0, 3))
        code = (EventInstruction * len(instructions))(*instructions)
        position = dll.create(c.byref(root))
        assert position
        actual = PositionImage()
        engine = ReferenceResolutionEngine(controller)
        try:
            assert dll.install_zone_program(position, c.byref(rule), code, len(code))
            entry = BattlefieldEntry(attached_to=host_index if attached else -1)
            assert dll.enter_battlefield(position, 0, c.byref(entry))
            if not attached:
                dll.image(position, c.byref(actual))
                assert actual.replacement.decision == 19 and actual.cards[0].zone == exile
                rebound = dll.create(c.byref(actual))
                assert rebound
                try:
                    choice = Action(31, 0, host_index)
                    assert dll.apply(rebound, choice) and dll.apply(position, choice)
                    observed = PositionImage()
                    dll.image(position, c.byref(actual))
                    dll.image(rebound, c.byref(observed))
                    assert bytes(actual) == bytes(observed)
                finally:
                    dll.destroy(rebound)

            context = ResolutionContext(controller=first)
            action = (AttachOperation(context, entrant, host, entering=True) if attached
                      else MoveCardOperation(context, entrant, z.BATTLEFIELD))
            assert engine.resolve_simultaneous(state, (action,)).success
            dll.image(position, c.byref(actual))
            assert entrant.definition is template.definition and entrant.attached_to is host
            assert actual.cards[0].attached_to == host_index and actual.cards[0].copied_kind == KIND["Pacifism"]
            assert actual.cards[0].zone == battlefield and dll.permanent_types(position, 0) == 8
            assert engine.resolve_simultaneous(state, (MoveCardOperation(context, host, z.EXILE),)).success
            assert dll.move_card(position, host_index, exile)
            dll.image(position, c.byref(actual))
            assert entrant.zone is z.GRAVEYARD and entrant.name == incoming
            assert actual.cards[0].zone == graveyard and not actual.cards[0].copied_kind
            assert actual.cards[0].attached_to == -1 and not actual.stack_size
            assert dll.hash(position) == dll.recompute_hash(position)
            assert dll.undo(position, 0)
            dll.image(position, c.byref(actual))
            assert bytes(actual) == bytes(root)
        finally:
            dll.destroy(position)

    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first = state.players[0]
    entrant = Card(CATALOG["Plains"], first)
    first.add_card(entrant, z.EXILE)
    controller.card_ids = state.card_ids = {id(entrant): 0}
    state.roster = 1
    root = project_position(state, [entrant], controller, True, 0)
    root.copy_entries = 1
    position = dll.create(c.byref(root))
    assert position
    try:
        entry = BattlefieldEntry(copied_kind=KIND["Pacifism"])
        assert dll.enter_battlefield(position, 0, c.byref(entry))
        action = MoveCardOperation(ResolutionContext(controller=first), entrant, z.BATTLEFIELD)
        action.entry_copy = CATALOG["Pacifism"]
        assert ReferenceResolutionEngine(controller).resolve_simultaneous(state, (action,)).success
        dll.image(position, c.byref(actual))
        assert entrant.zone == z.EXILE and actual.cards[0].zone == exile
        assert entrant.name == "Plains" and not actual.cards[0].copied_kind
        assert actual.cards[0].revision == root.cards[0].revision
    finally:
        dll.destroy(position)
    print("Aura copies matched Python for chosen, specified, missing and departing hosts")


def check_token_copy_entry(dll):
    from copy import copy
    from game.rules.permanents import TokenEntryOperation

    z = ZoneType
    prefix = ((1, 0, -1), PASS, PASS)
    controller = ScriptedController(prefix, 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)], active_player_idx=1)
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    cards = [Card(CATALOG[name], player) for name, player in (
        ("Goblin Gathering", second), ("Elvish Visionary", first), ("Serra Angel", first), ("Island", second),
    )]
    for card, zone in zip(cards, (z.HAND, z.BATTLEFIELD, z.BATTLEFIELD, z.DECK), strict=True):
        card.owner.add_card(card, zone)
    second.mana_pool.add({ManaType.RED: 3})
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    state.roster = len(cards)
    root = project_position(state, cards, controller, True, 0)
    root.copy_entries = root.event_programs = 1

    def copy_token(state, effect, operation):
        changed = copy(operation)
        changed.entry_copy = cards[1].definition
        return (changed,)

    state.replacement_rules = [ReplacementEffectDefinition(
        "one token copy", lambda s, e, op: isinstance(op, TokenEntryOperation) and op.destination is z.BATTLEFIELD,
        copy_token, priority=2, uses=1).bind()]
    rule = ZoneReplacement(ZONE[z.BATTLEFIELD], 0, 1, 1, 2, source_zone=-1, transform=4)
    code = (EventInstruction * 2)(EventInstruction(1, 14, 1), EventInstruction(21))
    position = dll.create(c.byref(root))
    assert position
    engine = ReferenceResolutionEngine(controller)
    actual = PositionImage()
    try:
        assert dll.install_zone_program(position, c.byref(rule), code, len(code))
        for action in prefix:
            assert dll.apply(position, Action(*action))
        assert dll.apply(position, Action(24, 4, -1))
        dll.image(position, c.byref(actual))
        assert actual.replacement.decision == 18 and actual.replacement.card == 4 and actual.card_count == 4
        imported = dll.create(c.byref(actual))
        assert imported
        try:
            choice = Action(30, 4, 1)
            assert dll.apply(position, choice) and dll.apply(imported, choice)
            restored = PositionImage()
            dll.image(position, c.byref(actual))
            dll.image(imported, c.byref(restored))
            assert bytes(restored) == bytes(actual)
        finally:
            dll.destroy(imported)
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        token, other = state.token_slots
        assert token.is_token and token.definition is cards[1].definition and other.name == "Goblin"
        assert actual.cards[4].kind == KIND["Goblin"] and actual.cards[4].copied_kind == KIND["Elvish Visionary"]
        assert actual.stack_size == 1 and actual.stack[0].controller_override == 2
        assert dll.move_card(position, 4, ZONE[z.GRAVEYARD])
        assert engine.resolve_simultaneous(state, (
            MoveCardOperation(ResolutionContext(controller=second), token, z.GRAVEYARD),
        )).success
        dll.image(position, c.byref(actual))
        assert not actual.cards[4].kind and not actual.cards[4].copied_kind and actual.stack_size == 1
        departed = dll.create(c.byref(actual))
        assert departed
        try:
            for action in (PASS, PASS):
                assert dll.apply(position, Action(*action)) and dll.apply(departed, Action(*action))
            returned = PositionImage()
            dll.image(position, c.byref(actual))
            dll.image(departed, c.byref(returned))
            assert bytes(returned) == bytes(actual)
        finally:
            dll.destroy(departed)
        controller.prefix = iter((PASS, PASS))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        assert cards[3].zone is z.HAND and actual.cards[3].zone == ZONE[z.HAND]
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(root)
    finally:
        dll.destroy(position)
    print("A copied token retained its trigger and player after leaving, with replay and undo")


def check_event_program_pool(dll):
    z = ZoneType
    controller = ScriptedController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 1
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    card = Card(CATALOG["Mountain"], state.players[0])
    card.owner.add_card(card, z.EXILE)
    controller.card_ids = state.card_ids = {id(card): 0}
    state.roster = 1
    root = project_position(state, [card], controller, True, 0)
    root.event_programs = 1
    position = dll.create(c.byref(root))
    assert position
    actual = PositionImage()
    saved = PositionImage()
    battlefield, exile = (ZONE[zone] for zone in (z.BATTLEFIELD, z.EXILE))
    rule = ZoneReplacement(battlefield, 0, 0, 1, 4, source_zone=exile, transform=1)
    taps = (EventInstruction * 260)(*[EventInstruction(9) for _ in range(260)])
    counters = (EventInstruction * 260)(*[EventInstruction(18, 0, 1) for _ in range(260)])
    try:
        assert dll.install_zone_program(position, c.byref(rule), taps, len(taps))
        dll.image(position, c.byref(saved))
        key = dll.hash(position)
        assert not dll.install_zone_program(position, c.byref(rule), counters, len(counters))
        dll.image(position, c.byref(actual))
        assert bytes(saved) == bytes(actual) and dll.hash(position) == key
        assert dll.move_card(position, 0, battlefield)
        assert dll.move_card(position, 0, exile)
        mark, key = dll.mark(position), dll.hash(position)
        dll.image(position, c.byref(saved))
        assert dll.install_zone_program(position, c.byref(rule), counters, len(counters))
        assert dll.move_card(position, 0, battlefield)
        dll.image(position, c.byref(actual))
        assert actual.event_code_count == len(counters)
        assert actual.cards[0].plus_counters == 1 and not actual.cards[0].tapped
        cloned = dll.create(c.byref(actual))
        assert cloned
        try:
            assert dll.hash(cloned) == dll.hash(position)
        finally:
            dll.destroy(cloned)
        assert dll.undo(position, mark) and dll.hash(position) == key
        dll.image(position, c.byref(actual))
        assert bytes(saved) == bytes(actual)
    finally:
        dll.destroy(position)
    print("The program pool reclaimed a 260-instruction rule and undid failed and successful installs")


def check_extended_targets(dll):
    z = ZoneType
    selected = (1, CAPACITY + 1, 2, CAPACITY)

    class CompositeController(ScriptedController):
        cast = True

        def _decide(self, request):
            if self.cast and isinstance(request, PriorityDecisionRequest):
                for option in request.option_space(self.policy):
                    if not isinstance(option, AbilityAction) or option.source is not cards[0]:
                        continue
                    targets = tuple(target_binding(option.action_generator.binding, self.card_ids, slot=f"signal_{i}")[0]
                                    for i in range(len(selected)))
                    if targets == selected:
                        self.cast = False
                        return DecisionResult(option)
                raise AssertionError("Composite bindings missing from Python's menu")
            return super()._decide(request)

    controller = CompositeController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    cards = [Card(CATALOG["Fourfold Signal"], first), Card(CATALOG["Serra Angel"], first),
             Card(CATALOG["Sworn Guardian"], second)]
    for card, zone in zip(cards, (z.HAND, z.BATTLEFIELD, z.BATTLEFIELD), strict=True):
        card.owner.add_card(card, zone)
    first.mana_pool.add({ManaType.RED: 1})
    state.roster = len(cards)
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    actual = PositionImage()
    try:
        assert dll.apply(position, Action(1, 0, -1, 1 << 16))
        assert dll.apply(position, Action(29, 0, selected[0]))
        dll.image(position, c.byref(actual))
        assert actual.decision == 17 and actual.draft_count == 1 and not actual.stack_size
        imported = dll.create(c.byref(actual))
        assert imported
        try:
            for target in selected[1:]:
                action = Action(29, 0, target)
                assert dll.apply(position, action) and dll.apply(imported, action)
            dll.image(position, c.byref(actual))
            loaded = PositionImage()
            dll.image(imported, c.byref(loaded))
            assert bytes(actual) == bytes(loaded)
        finally:
            dll.destroy(imported)
        assert actual.stack_size == 1 and actual.extra_bindings[0] & 511 == selected[2] + 1
        assert actual.extra_bindings[1] & 511 == selected[3] + 1
        stacked = dll.create(c.byref(actual))
        assert stacked
        dll.destroy(stacked)
        engine = ReferenceResolutionEngine(controller)
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        assert not controller.cast and len(state.stack.items) == 1
        assert engine.resolve_simultaneous(state, (
            MoveCardOperation(ResolutionContext(controller=first), cards[2], z.GRAVEYARD),
        )).success
        assert dll.move_card(position, 2, ZONE[z.GRAVEYARD])
        controller.prefix = iter((PASS, PASS))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        for action in (PASS, PASS):
            assert dll.apply(position, Action(*action))
        dll.image(position, c.byref(actual))
        expected = project_position(state, cards, controller, True, 0)
        assert list(actual.life) == [19, 19] and actual.cards[1].damage == 1
        assert bytes(actual) == bytes(expected)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(root)
    finally:
        dll.destroy(position)
    print("Four composite bindings matched Python through draft, stack, stale target and undo")


def check_target_range(dll):
    from game.game_actions.generation.command_action_builder import chosen_action

    z = ZoneType

    class RangeController(ScriptedController):
        cast = True

        def _decide(self, request):
            if self.cast and isinstance(request, PriorityDecisionRequest):
                self.cast = False
                definition, = cards[0].definition.abilities
                ability = definition.to_ability(cards[0], cards[0].owner)
                try:
                    chosen_action(ability, state, (cards[1:41],), x_value=39)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Python accepted more targets than the chosen X")
                return DecisionResult(chosen_action(ability, state, (cards[1:41],), x_value=40))
            return super()._decide(request)

    controller = RangeController((), 0)
    state = TokenReferenceState([Player([], controller, idx=i) for i in range(2)])
    state.turn.number = 3
    state.turn.phase = TurnPhase.PRECOMBAT_MAIN
    first, second = state.players
    cards = [Card(CATALOG["Rally the Line"], first), *(Card(CATALOG["Serra Angel"], second) for _ in range(41))]
    first.add_card(cards[0], z.HAND)
    for card in cards[1:]:
        second.add_card(card, z.BATTLEFIELD)
    first.mana_pool.add({ManaType.GREEN: 41})
    controller.card_ids = state.card_ids = {id(card): i for i, card in enumerate(cards)}
    state.roster = len(cards)
    root = project_position(state, cards, controller, True, 0)
    position = dll.create(c.byref(root))
    assert position
    actual = PositionImage()
    try:
        result = SearchResult()
        assert dll.search(position, 32, 4, c.byref(result)) and result.trajectories == 32
        assert dll.mark(position) == 0
        assert not dll.apply(position, Action(1, 0, -1, (41 << 16) | (39 << 5)))
        assert dll.apply(position, Action(1, 0, -1, (41 << 16) | (40 << 5)))
        assert not dll.apply(position, Action(29, 0, 3))  # Too few later legal targets.
        for target in range(1, 33):
            assert dll.apply(position, Action(29, 0, target))
        assert not dll.apply(position, Action(29, 0, 32))  # The same target slot cannot repeat a creature.
        dll.image(position, c.byref(actual))
        assert actual.draft_count == 32 and actual.draft_bindings[31] & 511 == 33
        restored = dll.create(c.byref(actual))
        assert restored
        try:
            for target in range(33, 41):
                assert dll.apply(restored, Action(29, 0, target))
                assert dll.apply(position, Action(29, 0, target))
            expected = PositionImage()
            dll.image(position, c.byref(actual))
            dll.image(restored, c.byref(expected))
            assert bytes(actual) == bytes(expected)
            assert actual.stack_size == 1 and actual.extra_bindings[37] & 511 == 41
        finally:
            dll.destroy(restored)
        stacked = dll.create(c.byref(actual))
        assert stacked
        dll.destroy(stacked)

        engine = ReferenceResolutionEngine(controller)
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        assert not controller.cast and len(state.stack.items) == 1
        assert engine.resolve_simultaneous(state, (
            MoveCardOperation(ResolutionContext(controller=first), cards[2], z.EXILE),
        )).success
        assert dll.move_card(position, 2, ZONE[z.EXILE])
        controller.prefix = iter((PASS, PASS))
        try:
            PriorityWindow(state, PriorityWindowContext(True), ActionProcessor(engine)).run()
        except DecisionReached:
            pass
        for action in (PASS, PASS):
            assert dll.apply(position, Action(*action))
        dll.image(position, c.byref(actual))
        expected = project_position(state, cards, controller, True, 0)
        assert [row.temporary_power for row in actual.cards[1:42]] == [1, 0] + [1] * 38 + [0]
        assert bytes(actual) == bytes(expected)
        assert dll.hash(position) == dll.recompute_hash(position)
        assert dll.undo(position, 0)
        dll.image(position, c.byref(actual))
        assert bytes(actual) == bytes(root)

        for count in (0, 2):
            action = Action(1, 0, -1, ((count + 1) << 16) | (count << 5))
            assert dll.apply(position, action)
            if count:
                assert dll.apply(position, Action(29, 0, 1))
                assert dll.apply(position, Action(29, 0, 2))
                assert dll.move_card(position, 1, ZONE[z.EXILE])
                assert dll.move_card(position, 2, ZONE[z.EXILE])
            for step in (PASS, PASS):
                assert dll.apply(position, Action(*step))
            dll.image(position, c.byref(actual))
            assert not actual.stack_size and not any(row.temporary_power for row in actual.cards)
            assert dll.undo(position, 0)
    finally:
        dll.destroy(position)
    print("A single target slot matched Python with 40 choices and one stale target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--repeat", type=int, default=501)
    parser.add_argument("--case", choices=CASES + TURN_CASES, action="append")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    assert KIND.keys() - {"Goblin", "Spirit", "Cat"} == CATALOG.keys()
    dll = load_library(args.library)
    if not args.case:
        check_zone_moves(dll)
        check_control_changes(dll)
        check_zone_replacement(dll)
        check_zone_replacement(dll, keep_lethal=True)
        check_zone_entry_transforms(dll)
        check_projected_entry_conditions(dll)
        check_token_entry_replacements(dll)
        check_event_program(dll)
        check_draw_replacement_program(dll)
        check_event_program_pool(dll)
        check_copy_entry(dll)
        check_aura_copy_entry(dll)
        check_token_copy_entry(dll)
        check_extended_targets(dll)
        check_target_range(dll)
        check_layers_composite_and_source_facts(dll)
        check_layer_dependencies(dll)
        check_type_layers(dll)
        check_dynamic_type_dependencies(dll)
        check_trigger_continuation_source_amounts(dll)
        check_temporary_control_and_ability_loss(dll)
        check_final_zone_dispatch(dll)
        check_move_batch_replacement(dll, "world_shaper")
        check_move_batch_replacement(dll, "bad_deal")
        check_entry_batch_control_order(dll)
        check_deathtouch_move_retry(dll)
        check_replacement_choices(dll)
        check_replacement_choices(dll, optional=True)
        check_replacement_choices(dll, optional=True, accept_first=False)
        check_damage_replacements(dll)
        check_damage_replacements(dll, creature=True)
        check_damage_conditions(dll)
        check_bound_replacements(dll)
        check_draw_replacement(dll)
        check_draw_replacement(dll, cancel_move=True)
        check_combat_damage_replacement(dll)
        check_creature_combat_replacement(dll)
        check_shared_damage_budget(dll)
        check_nonbattlefield_replacement(dll)
        check_flexible_payments(dll)
        check_modal_and_activation_choices(dll)
        check_defined_cast_zones(dll)
        check_heuristic_prior(dll)
    for case in args.case or CASES + TURN_CASES:
        run(dll, case, args.repeat)


if __name__ == "__main__":
    main()
