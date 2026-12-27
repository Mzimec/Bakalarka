"""Build the Python catalog from shared immutable rule definitions."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import lru_cache

from immutabledict import immutabledict

from game.cards.rule_catalog import (
    CharacteristicLayer, Comparison, Duration, Event, Op, PredicateField, PredicateOp, RULE_CARDS,
    RecipientController, SourceCharacteristic, Target, TokenKind, SacrificeKind, StaticRecipient, CreatureTargetFilter,
)
from game.cards.starter_cards import (
    DamageTargetEffect, DestroyEffect, DrawCardsEffect, TemporaryModifierEffect, TemporaryModifierOperation,
    _activated_ability, _creature, _slot, _spell, _trigger, _effect_subdef, _cast_ability,
    AttackCondition, LifeGainCondition, OneOrMoreAttackCondition, PutCounterEffect,
    BlockedCondition, CreateTokensEffect, RED_GOBLIN, WHITE_CAT, WHITE_SPIRIT,
)
from game.cards.starter_support import ScryEffect, targets
from game.enums import CardSubtype, CardType, CounterType, SAVariableType, TurnPhase, ZoneType
from game.game_actions.card_effects import TapSourceEffect
from game.game_actions.advanced_effects import SacrificeEffect
from game.game_actions.control_effects import CounterSpellEffect, DestroyAllCreaturesEffect, SpellTargetSpec
from game.game_actions.data_structs.ability import CastSpellAbilityDefinition
from game.game_actions.data_structs.action_node import EffectActionNode, ImmutableEffectToSlotMap, OrActionNode
from game.game_actions.data_structs.effect import Effect
from game.game_actions.data_structs.operation import Operation
from game.game_actions.life_effects import GainLifeOperation
from game.game_actions.mana_effects import AddManaEffect
from game.game_actions.triggers.trigger_condition import DiesCondition, EntersBattlefieldCondition, StepCondition, OpposingCreatureDiesCondition
from game.game_state import CardDefinition
from game.game_state.continuous_rules import StaticContinuousRule
from game.game_state.layers import SwitchPowerToughness, lose_all_abilities_modifiers
from game.game_state.modifier import (
    AddIntModifier, AddSetModifier, DynamicTargetingStrategy, MultiplyIntModifier, RemoveSetModifier, SetModifier,
)
from game.game_state.registers.card_register import IK_CONTROLLER, IK_OWNER, IK_SUBTYPE, IK_TYPE, IK_ZONE
from game.mana.mana_value import ImmutableManaValue
from game.operations.card_operations import DamageCreatureOperation, DamagePlayerOperation, MoveCardOperation
from game.stat_type import STAT_CONTROLLER, STAT_GENERIC_COST_REDUCTION, STAT_KEYWORDS, STAT_POWER, STAT_TOUGHNESS, STAT_TYPES
from game.rules.lands import mana_ability
from game.target.target_selector import MinMaxTegetSelector
from game.target.target_spec import QueryTargetSpec, TargetSpec
from helper.query_system.query import DifferenceQuery, EqQuery


_TARGET_TYPES = {
    Target.CREATURE: CardType.CREATURE,
    Target.ARTIFACT: CardType.ARTIFACT,
    Target.ENCHANTMENT: CardType.ENCHANTMENT,
}


def _matches_creature_characteristics(card, state, spec):
    if not all(card.has_keyword(state, keyword) for keyword in spec.required_keywords):
        return False
    if any(card.has_keyword(state, keyword) for keyword in spec.excluded_keywords):
        return False
    for minimum, maximum, getter in (
        (spec.minimum_power, spec.maximum_power, card.get_power),
        (spec.minimum_toughness, spec.maximum_toughness, card.get_toughness),
    ):
        if minimum is not None or maximum is not None:
            value = getter(state)
            if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
                return False
    return True


@dataclass(frozen=True)
class ScopedTargetSpec(TargetSpec):
    target: Target
    relation: RecipientController
    creature_filter: CreatureTargetFilter | None = None

    def __post_init__(self):
        if self.creature_filter is not None and (
                self.target is not Target.CREATURE or not isinstance(self.creature_filter, CreatureTargetFilter)):
            raise ValueError("creature target filter requires a battlefield creature")

    def printed_query(self):
        query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD) & EqQuery(IK_TYPE, _TARGET_TYPES[self.target])
        if self.creature_filter is not None and self.creature_filter.subtype is not None:
            query &= EqQuery(IK_SUBTYPE, self.creature_filter.subtype)
        return query

    def _permitted(self, candidate_controller, controller):
        return (self.relation is RecipientController.ANY
                or (candidate_controller is controller) == (self.relation is RecipientController.OWN))

    def is_valid_target(self, target, source, controller, state, reserved=None):
        if self.creature_filter is None:
            return super().is_valid_target(target, source, controller, state, reserved)
        if reserved and target in reserved:
            return False
        return (state.card_register.contains(self.printed_query(), target)
                and self._permitted(target.get_controller(state), controller)
                and _matches_creature_characteristics(target, state, self.creature_filter))

    def generate_candidates(self, source, controller, state, reserved=None):
        candidates = state.active_players if self.target is Target.PLAYER else state.query_cards(self.printed_query())
        for candidate in candidates:
            who = candidate if self.target is Target.PLAYER else candidate.get_controller(state)
            if (self._permitted(who, controller) and (not reserved or candidate not in reserved)
                    and (self.creature_filter is None
                         or _matches_creature_characteristics(candidate, state, self.creature_filter))):
                yield candidate


def _target_slot(program):
    target = program.target
    if target is Target.PLAYER or program.target_relation is not RecipientController.ANY or program.target_filter is not None:
        if target is not Target.PLAYER and target not in _TARGET_TYPES:
            raise ValueError("unsupported controller-restricted target")
        return _slot(program.slot, ScopedTargetSpec(target, program.target_relation, program.target_filter))
    if target is Target.ANY_DAMAGEABLE:
        return _slot(program.slot)
    if target is Target.SPELL:
        return _slot(program.slot, SpellTargetSpec())
    if target is Target.GRAVEYARD_CARD:
        query = EqQuery(IK_ZONE, ZoneType.GRAVEYARD)
    elif target is Target.BATTLEFIELD_PERMANENT:
        query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD)
    elif target in _TARGET_TYPES:
        query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD) & EqQuery(IK_TYPE, _TARGET_TYPES[target])
    else:
        raise ValueError(f"unsupported target {target!r}")
    return _slot(program.slot, QueryTargetSpec(query))


class _VariableDamageEffect(Effect):
    def __init__(self, key, slot, amount):
        super().__init__(key)
        self.slot_key, self.amount = slot, amount

    def to_operations(self, state, context):
        amount = self.amount + context.param_ctx.x_variables.get(SAVariableType.X, 0)
        for target in targets(context, self.slot_key):
            operation = DamagePlayerOperation if target in state.players else DamageCreatureOperation
            yield operation(context, target, amount)

    def get_info(self):
        return "Deal X damage to any target."


class _ExileTargetEffect(Effect):
    def __init__(self, key, slot):
        super().__init__(key)
        self.slot_key = slot

    def to_operations(self, state, context):
        for card in targets(context, self.slot_key):
            yield MoveCardOperation(context, card, ZoneType.EXILE)

    def get_info(self):
        return "Exile the selected card."


class _ReturnTargetEffect(Effect):
    def __init__(self, key, slot):
        super().__init__(key)
        self.slot_key = slot

    def to_operations(self, state, context):
        for card in targets(context, self.slot_key):
            yield MoveCardOperation(context, card, ZoneType.HAND)

    def get_info(self):
        return "Return the selected permanent to its owner's hand."


class _TargetCounterEffect(PutCounterEffect):
    def __init__(self, key, slot, amount):
        self.slot_key = slot
        super().__init__(key, counter=CounterType.PLUS_ONE, amount=amount,
                         source=False, target_getter=self._targets)

    def _targets(self, state, context):
        return targets(context, self.slot_key)

    def get_info(self):
        return f"Put {self.amount} power/toughness counters on the selected creature."


class _SequenceEffect(Effect):
    def __init__(self, key, commands, slot, description):
        super().__init__(key)
        self.commands, self.slot_key, self.description = commands, slot, description

    def to_operations(self, state, context):
        for command in self.commands:
            yield from command.to_operations(state, context)

    def get_info(self):
        return self.description or " Then ".join(command.get_info() for command in self.commands)


def _matches(rule, state, controller, target=None):
    match rule.op:
        case PredicateOp.ALL:
            return all(_matches(child, state, controller, target) for child in rule.children)
        case PredicateOp.ANY:
            return any(_matches(child, state, controller, target) for child in rule.children)
        case PredicateOp.NEGATE:
            return not _matches(rule.children[0], state, controller, target)
    match rule.field:
        case PredicateField.CONTROLLER_LIFE:
            value = controller.health
        case PredicateField.OPPONENT_LIFE:
            value = state.players[1 - controller.idx].health
        case PredicateField.TURN:
            value = state.turn.number
        case PredicateField.PHASE:
            value = state.turn.phase.value
        case _:
            if target is None or target in state.players or target.zone is not ZoneType.BATTLEFIELD:
                return False
            match rule.field:
                case PredicateField.TARGET_POWER:
                    value = target.get_power(state)
                case PredicateField.TARGET_TOUGHNESS:
                    value = target.get_toughness(state)
                case PredicateField.TARGET_DAMAGE:
                    value = target.state.damage_marked
                case PredicateField.TARGET_COUNTERS:
                    value = target.state.counters.get(CounterType.PLUS_ONE, 0)
                case PredicateField.TARGET_CONTROLLER:
                    value = target.get_controller(state).idx
                case PredicateField.TARGET_TAPPED:
                    value = target.is_tapped
            if value is None:
                return False
    match rule.comparison:
        case Comparison.EQUAL:
            return value == rule.value
        case Comparison.AT_LEAST:
            return value >= rule.value
        case Comparison.AT_MOST:
            return value <= rule.value


@dataclass(frozen=True)
class _ConditionalCast(CastSpellAbilityDefinition):
    conditions: tuple = ()

    def validation_error(self, source, controller, state):
        error = super().validation_error(source, controller, state)
        if error is None and not all(_matches(condition, state, controller) for condition in self.conditions):
            return "The selected spell modes are unavailable in this position."
        return error


class _ConditionalEffect(Effect):
    def __init__(self, effect, rule, slot):
        super().__init__(effect.key)
        self.effect, self.rule, self.slot_key = effect, rule, slot

    def to_operations(self, state, context):
        target = next(iter(targets(context, self.slot_key)), None) if self.slot_key else None
        if _matches(self.rule, state, context.controller, target):
            yield from self.effect.to_operations(state, context)

    def get_info(self):
        return self.effect.get_info()


class _GainLife(Effect):
    def __init__(self, key, amount, source_amount):
        super().__init__(key)
        self.amount, self.source_amount = amount, source_amount

    def to_operations(self, state, context):
        amount = self.amount
        if self.source_amount:
            facts = context.source_last_known
            live = context.matches_source_incarnation()
            source = context.source
            match self.source_amount:
                case SourceCharacteristic.POWER:
                    amount = source.get_power(state) if live else facts.power if facts is not None else 0
                case SourceCharacteristic.TOUGHNESS:
                    amount = source.get_toughness(state) if live else facts.toughness if facts is not None else 0
                case SourceCharacteristic.COUNTERS:
                    counters = source.state.counters if live else facts.counters if facts is not None else {}
                    amount = counters.get(CounterType.PLUS_ONE, 0)
        if amount and amount > 0:
            yield GainLifeOperation(context, amount)

    def get_info(self):
        if self.source_amount:
            return f"Gain life using the source's {self.source_amount.name.lower()}."
        return f"Gain {self.amount} life."


def _layer_modifiers(layers, state, controller):
    result = {STAT_POWER: [], STAT_TOUGHNESS: [], STAT_KEYWORDS: []}
    numeric = {CharacteristicLayer.SET_PT: SetModifier, CharacteristicLayer.ADD_PT: AddIntModifier,
               CharacteristicLayer.MULTIPLY_PT: MultiplyIntModifier}
    for change in layers:
        if change.layer is CharacteristicLayer.KEYWORD:
            if change.grant:
                result[STAT_KEYWORDS].append(AddSetModifier(frozenset(change.grant)))
            if change.remove:
                result[STAT_KEYWORDS].append(RemoveSetModifier(frozenset(change.remove)))
        elif change.layer is CharacteristicLayer.TYPE:
            modifiers = result.setdefault(STAT_TYPES, [])
            if change.add_types:
                modifiers.append(AddSetModifier(frozenset(change.add_types)))
            if change.remove_types:
                modifiers.append(RemoveSetModifier(frozenset(change.remove_types)))
        elif change.layer is CharacteristicLayer.CONTROL:
            who = state.players[1 - controller.idx] if change.power else controller
            result.setdefault(STAT_CONTROLLER, []).append(SetModifier(who))
        elif change.layer is CharacteristicLayer.SUPPRESS_ABILITIES:
            for stat, modifiers in lose_all_abilities_modifiers().items():
                result.setdefault(stat, []).extend(modifiers)
        elif change.layer is CharacteristicLayer.SWITCH_PT:
            result[STAT_POWER].append(SwitchPowerToughness())
            result[STAT_TOUGHNESS].append(SwitchPowerToughness())
        else:
            modifier = numeric[change.layer]
            result[STAT_POWER].append(modifier(change.power))
            result[STAT_TOUGHNESS].append(modifier(change.toughness))
    return {stat: tuple(mods) for stat, mods in result.items() if mods}


class _LayerEffect(Effect):
    def __init__(self, key, slot, changes, selector):
        super().__init__(key)
        self.slot_key, self.changes, self.selector = slot, changes, selector

    def to_operations(self, state, context):
        targeting = None
        if self.selector:
            selector = self.selector
            query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD) & tuple(EqQuery(IK_TYPE, kind) for kind in selector.required)
            if selector.controller is not RecipientController.ANY:
                who = (context.controller if selector.controller is RecipientController.OWN
                       else state.players[1 - context.controller.idx])
                query &= EqQuery(IK_CONTROLLER, who)
            if selector.excluded:
                query = DifferenceQuery(query, tuple(EqQuery(IK_TYPE, kind) for kind in selector.excluded))
            targeting = DynamicTargetingStrategy(QueryTargetSpec(query))
            chosen = ()
        else:
            chosen = tuple(card for card in targets(context, self.slot_key) if card.zone is ZoneType.BATTLEFIELD)
            if not chosen:
                return
        if not any(change.tag or change.depends_on for change in self.changes):
            modifiers = _layer_modifiers(self.changes, state, context.controller)
            yield TemporaryModifierOperation(context, chosen, modifiers, self.key, targeting=targeting)
            return
        operations = [
            TemporaryModifierOperation(context, chosen, _layer_modifiers((change,), state, context.controller),
                                       self.key, targeting=targeting)
            for change in self.changes
        ]
        keys = {change.tag: operation.effect_key for change, operation in zip(self.changes, operations) if change.tag}
        for change, operation in zip(self.changes, operations):
            operation.depends_on = frozenset(keys[tag] for tag in change.depends_on)
            yield operation

    def get_info(self):
        return "Apply layered changes until cleanup."


def _creature_query(subtype):
    query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD) & EqQuery(IK_TYPE, CardType.CREATURE)
    return query & EqQuery(IK_SUBTYPE, subtype) if subtype is not None else query


@dataclass(frozen=True)
class StaticStatSpec(TargetSpec):
    modifier: object

    def generate_candidates(self, source, controller, state, reserved=None):
        modifier = self.modifier
        controller = source.get_controller(state)
        if modifier.recipient is StaticRecipient.SELF:
            if (source.get_zone() == ZoneType.BATTLEFIELD and controller.health >= modifier.minimum_life
                    and (not reserved or source not in reserved)):
                yield source
            return
        query = _creature_query(modifier.subtype) & EqQuery(IK_CONTROLLER, controller)
        for card in state.query_cards(query):
            if (card is not source and (not reserved or card not in reserved)
                    and all(card.has_keyword(state, keyword) for keyword in modifier.required_keywords)):
                yield card


def _stat_modifiers(power, toughness, grant_keywords=()):
    result = {stat: (AddIntModifier(delta),) for stat, delta in
              ((STAT_POWER, power), (STAT_TOUGHNESS, toughness)) if delta}
    if grant_keywords:
        result[STAT_KEYWORDS] = (AddSetModifier(frozenset(grant_keywords)),)
    return result


@dataclass(frozen=True)
class SpellDiscountSpec(TargetSpec):
    modifier: object

    def generate_candidates(self, source, controller, state, reserved=None):
        mod = self.modifier
        query = EqQuery(IK_ZONE, ZoneType.HAND) & EqQuery(IK_OWNER, source.get_controller(state))
        for card in state.query_cards(query):
            if reserved and card in reserved:
                continue
            # Native cost planning uses printed characteristics of the spell.
            kinds = card.definition.types
            if CardType.LAND in kinds:
                continue
            if mod.recipient is StaticRecipient.OWN_CREATURE_SPELLS:
                if (CardType.CREATURE not in kinds or (mod.subtype is not None and mod.subtype not in card.definition.subtypes)
                        or not set(mod.required_keywords).issubset(card.definition.keywords)):
                    continue
            elif mod.recipient is StaticRecipient.OWN_ARTIFACT_SPELLS:
                if CardType.ARTIFACT not in kinds:
                    continue
            elif mod.recipient is StaticRecipient.OWN_INSTANT_SORCERY_SPELLS:
                if not kinds.intersection({CardType.INSTANT, CardType.SORCERY}):
                    continue
            yield card


def _continuous(rule):
    result = []
    for index, modifier in enumerate(rule.continuous):
        if modifier.generic_discount:
            target = SpellDiscountSpec(modifier)
            mods = {STAT_GENERIC_COST_REDUCTION: (AddIntModifier(modifier.generic_discount),)}
        else:
            target = StaticStatSpec(modifier)
            mods = _stat_modifiers(modifier.power, modifier.toughness)
        result.append(StaticContinuousRule(f"{rule.id}_static_{index}", target, mods))
    return tuple(result)


class ConditionalManaEffect(AddManaEffect):
    """Pure conditional amount, shared by explicit activation and payment planning."""
    def __init__(self, key, production):
        super().__init__(key, production.color, production.amount)
        self.production = production

    def get_amount(self, state, context):
        query = _creature_query(None) & EqQuery(IK_CONTROLLER, context.controller)
        return (self.production.enhanced_amount
                if any(card.get_power(state) >= self.production.power_threshold for card in state.query_cards(query))
                else self.amount)

    def get_info(self):
        return f"Add {self.amount} {self.mana.name} mana, or {self.production.enhanced_amount} at the power threshold."


def build_mana_ability(production):
    ability = mana_ability(production.color)
    key = "add_" + production.color.name.lower()
    effect = (ConditionalManaEffect(key, production) if production.power_threshold
              else AddManaEffect(key, production.color, production.amount))
    return replace(ability, action_subdefs=(_effect_subdef((effect,)),))


def _group_members(state, context, group):
    query = _creature_query(group.subtype)
    if group.controller is not RecipientController.ANY:
        who = context.controller if group.controller is RecipientController.OWN else state.players[1 - context.controller.idx]
        query &= EqQuery(IK_CONTROLLER, who)
    # Freeze all members before executing any effects, using evaluated stats.
    return tuple(card for card in state.query_cards(query)
                 if (not group.exclude_source or card is not context.source)
                 and _matches_creature_characteristics(card, state, group))


class _DestroyCreatureGroupOperation(Operation):
    """Match the simultaneous-destruction boundary of DestroyAllCreaturesOperation."""
    def __init__(self, context, group):
        super().__init__(context)
        self.group = group

    def execute(self, state):
        from game.game_actions.resolution.replacement_effects import ReplacementResolver
        moves = tuple(MoveCardOperation(self.context, card, ZoneType.GRAVEYARD)
                      for card in _group_members(state, self.context, self.group)
                      if not card.has_keyword(state, "indestructible"))
        return [event for operation in ReplacementResolver().replace(state, moves)
                for event in (operation.execute(state) or ())]


class CreatureGroupEffect(Effect):
    """Untargeted, selected at resolution; stat modifiers lock card incarnations."""
    def __init__(self, key, spec):
        super().__init__(key)
        self.spec = spec

    def to_operations(self, state, context):
        if self.spec.op is Op.DESTROY_GROUP:
            yield _DestroyCreatureGroupOperation(context, self.spec.group)
        else:
            chosen = _group_members(state, context, self.spec.group)
            if chosen:
                yield TemporaryModifierOperation(context, chosen,
                    _stat_modifiers(self.spec.amount, self.spec.toughness, self.spec.grant_keywords), self.key)

    def get_info(self):
        return ("Destroy matching creatures." if self.spec.op is Op.DESTROY_GROUP
                else "Adjust matching creatures until cleanup.")


def _command(spec, key, slot):
    effect = _unconditional_command(spec, key, slot)
    return _ConditionalEffect(effect, spec.condition, slot) if spec.condition else effect


def _unconditional_command(spec, key, slot):
    match spec.op:
        case Op.MODIFY_GROUP | Op.DESTROY_GROUP:
            if slot is not None or spec.group is None:
                raise ValueError("group instructions must be untargeted")
            return CreatureGroupEffect(key, spec)
        case Op.DAMAGE:
            if spec.adds_x:
                return _VariableDamageEffect(key, slot, spec.amount)
            return DamageTargetEffect(key, spec.amount, slot)
        case Op.ADJUST_STATS:
            if spec.duration is not Duration.UNTIL_CLEANUP:
                raise ValueError(f"unsupported stat modifier duration {spec.duration!r}")
            modifiers = _stat_modifiers(spec.amount, spec.toughness, spec.grant_keywords)
            return TemporaryModifierEffect(key, modifiers, slot_key=slot)
        case Op.DESTROY:
            return DestroyEffect(key, slot)
        case Op.EXILE:
            return _ExileTargetEffect(key, slot)
        case Op.RETURN_TO_HAND:
            if slot is None:
                raise ValueError("return to hand requires a bound permanent")
            return _ReturnTargetEffect(key, slot)
        case Op.SCRY:
            return ScryEffect(key, spec.amount)
        case Op.DRAW:
            return DrawCardsEffect(key, spec.amount)
        case Op.COUNTER:
            return CounterSpellEffect(key)
        case Op.DESTROY_ALL_CREATURES:
            return DestroyAllCreaturesEffect(key)
        case Op.APPLY_LAYERS:
            if spec.duration is not Duration.UNTIL_CLEANUP:
                raise ValueError("unsupported layer duration")
            return _LayerEffect(key, slot, spec.layers, spec.type_selector)
        case Op.GAIN_LIFE:
            return _GainLife(key, spec.amount, spec.source_amount)
        case Op.CREATE_TOKENS:
            if slot is not None or not 1 <= spec.amount <= 8 or spec.token is None:
                raise ValueError("CREATE_TOKENS requires an untargeted, bounded token definition")
            definition = {TokenKind.GOBLIN: RED_GOBLIN, TokenKind.SPIRIT: WHITE_SPIRIT,
                          TokenKind.CAT: WHITE_CAT}[spec.token]
            return CreateTokensEffect(key, definition, spec.amount)
        case Op.PLUS_COUNTER:
            if not 1 <= spec.amount <= 127:
                raise ValueError("PLUS_COUNTER requires a bounded positive counter amount")
            if slot is not None:
                return _TargetCounterEffect(key, slot, spec.amount)
            return PutCounterEffect(key, counter=CounterType.PLUS_ONE, amount=spec.amount)
        case _:
            raise ValueError(f"unsupported operation {spec.op!r}")


def _program(spec):
    if spec is None:
        raise ValueError("missing spell program")
    slots = (_target_slot(spec),) if spec.target is not None else ()
    if spec.target_range is not None:
        slot, = slots
        selector = MinMaxTegetSelector(*spec.target_range, is_target_repeatable=False)
        resolver = replace(slot.target_resolver, target_selector=selector)
        slots = (replace(slot, target_resolver=resolver, maximum_count_is_x=spec.target_maximum_is_x),)
    slot = spec.slot if slots else None
    if len(spec.commands) == 1:
        return _command(spec.commands[0], spec.key, slot), slots
    if not spec.commands:
        raise ValueError(f"program {spec.key!r} must contain an operation")
    steps = tuple(_command(command, f"{spec.key}:{index}", slot) for index, command in enumerate(spec.commands))
    return _SequenceEffect(spec.key, steps, slot, spec.description), slots


def _trigger_condition(event):
    """Lower generic source/controller-scoped events; no card-specific predicates."""
    match event:
        case Event.SELF_ENTERS:
            return EntersBattlefieldCondition(source_only=True)
        case Event.SELF_DIES:
            return DiesCondition(source_only=True)
        case Event.OTHER_OWN_CREATURE_DIES:
            return DiesCondition(another=True, controlled_only=True)
        case Event.OTHER_CREATURE_DIES:
            return DiesCondition(another=True)
        case Event.OPPOSING_CREATURE_DIES:
            return OpposingCreatureDiesCondition()
        case Event.OTHER_CREATURE_ENTERS:
            return EntersBattlefieldCondition(another=True, controlled_only=True, card_type=CardType.CREATURE)
        case Event.LIFE_GAINED:
            return LifeGainCondition()
        case Event.ATTACKS:
            return AttackCondition(source_only=True, controlled_only=True)
        case Event.OWN_CREATURE_ATTACKS:
            return AttackCondition(controlled_only=True)
        case Event.OWN_ATTACK_GROUP:
            return OneOrMoreAttackCondition()
        case Event.BECOMES_BLOCKED:
            return BlockedCondition()
        case Event.ANY_CREATURE_ATTACKS:
            return AttackCondition(controlled_only=False)
        case Event.UPKEEP:
            return StepCondition(TurnPhase.UPKEEP, controller_turn_only=True)
        case Event.END_STEP:
            return StepCondition(TurnPhase.END_STEP, controller_turn_only=True)
        case _:
            raise ValueError(f"unsupported trigger event {event!r}")


@dataclass(frozen=True)
class SacrificeCreatureSpec(TargetSpec):
    """Choose one controlled creature of the printed subtype as a cost, not an effect target."""
    subtype: CardSubtype

    def printed_query(self):
        return (EqQuery(IK_ZONE, ZoneType.BATTLEFIELD) & EqQuery(IK_TYPE, CardType.CREATURE)
                & EqQuery(IK_SUBTYPE, self.subtype))

    def generate_candidates(self, source, controller, state, reserved=None):
        for card in state.query_cards(self.printed_query() & EqQuery(IK_CONTROLLER, controller)):
            if not reserved or card not in reserved:
                yield card


@dataclass(frozen=True)
class SacrificeKindSpec(TargetSpec):
    kind: SacrificeKind

    def printed_query(self):
        query = EqQuery(IK_ZONE, ZoneType.BATTLEFIELD)
        return query if self.kind is SacrificeKind.SELF else query & EqQuery(IK_TYPE, CardType.CREATURE)

    def generate_candidates(self, source, controller, state, reserved=None):
        for card in state.query_cards(self.printed_query() & EqQuery(IK_CONTROLLER, controller)):
            if self.kind is SacrificeKind.SELF and card is not source:
                continue
            if self.kind is SacrificeKind.OTHER_CREATURE and card is source:
                continue
            if not reserved or card not in reserved:
                yield card


def _build_activation(activation):
    effect, slots = _program(activation.program)
    key = activation.program.key
    mana = ImmutableManaValue(activation.mana)
    ability = _activated_ability(
        key, mana_cost=mana, cost_effects=(TapSourceEffect(key + ":tap"),) if activation.tap else (),
        action_effects=(effect,), slots=slots,
    )
    if activation.sacrifice_subtype is not None or activation.sacrifice_kind is not None:
        if activation.tap or (activation.sacrifice_subtype is not None and activation.sacrifice_kind is not None):
            raise ValueError("unsupported combined sacrifice cost")
        spec = (SacrificeCreatureSpec(activation.sacrifice_subtype) if activation.sacrifice_subtype is not None
                else SacrificeKindSpec(activation.sacrifice_kind))
        cost_slot = _slot("sacrifice", spec)
        cost = _effect_subdef((SacrificeEffect(key + ":sacrifice"),), slots=(cost_slot,), mana_cost=mana)
        ability = replace(ability, cost_subdefs=(cost,))
    return ability


def _build_card(rule):
    try:
        if rule.kind is CardType.LAND:
            triggers = []
            for trigger in rule.triggers:
                effect, slots = _program(trigger.program)
                triggers.append(_trigger(trigger.program.key, _trigger_condition(trigger.event), (effect,), slots))
            return CardDefinition(name=rule.name, mana_cost=None,
                types=frozenset({CardType.LAND}), colors=frozenset(),
                color_identity=frozenset(p.color for p in rule.mana_abilities),
                abilities=frozenset(build_mana_ability(p) for p in rule.mana_abilities),
                oracle_text=rule.oracle, enters_tapped=rule.enters_tapped,
                triggers=frozenset(triggers))
        if rule.kind in (CardType.CREATURE, CardType.ARTIFACT, CardType.ENCHANTMENT):
            activations = [build_mana_ability(production) for production in rule.mana_abilities]
            for activation in rule.activations:
                activations.append(_build_activation(activation))
            triggers = []
            for trigger in rule.triggers:
                condition = _trigger_condition(trigger.event)
                effect, slots = _program(trigger.program)
                triggers.append(_trigger(trigger.program.key, condition, (effect,), slots))
            if rule.kind is CardType.CREATURE:
                card = _creature(
                    rule.name, rule.mana, rule.subtypes, rule.power, rule.toughness,
                    keywords=rule.keywords, abilities=activations, triggers=triggers,
                    color=rule.color, oracle_text=rule.oracle,
                )
            else:
                card = CardDefinition(name=rule.name, mana_cost=rule.mana,
                    colors=frozenset(rule.printed_colors), color_identity=frozenset(rule.printed_colors),
                    types=frozenset({rule.kind}), keywords=frozenset(rule.keywords),
                    abilities=frozenset({_cast_ability(rule.name, rule.mana, permanent=True), *activations}),
                    triggers=frozenset(triggers), oracle_text=rule.oracle)
        elif rule.kind in (CardType.INSTANT, CardType.SORCERY):
            programs = tuple(_program(mode.program) for mode in rule.modes) if rule.modes else (_program(rule.program),)
            effects = tuple(effect for effect, _ in programs)
            card = _spell(
                rule.name, rule.mana, rule.kind, effects,
                slots=tuple(slot for _, slots in programs for slot in slots),
                keywords=rule.keywords, color=rule.color, oracle_text=rule.oracle,
            )
        else:
            raise ValueError(f"unsupported card type {rule.kind!r}")

        cast = next(ability for ability in card.abilities if ability.is_spell)
        abilities = card.abilities - {cast}
        cast = replace(cast, allowed_zones=frozenset(rule.cast_zones))
        composite = rule.choice is not None or any(mode.condition for mode in rule.modes)
        casts = [cast]
        if rule.modes and composite:
            action, = cast.action_subdefs
            leave_stack, = action.effects - set(effects)
            params = {field.name: getattr(cast, field.name) for field in fields(cast) if field.init}
            casts = []
            for index, selected in enumerate(rule.mode_combinations(), 1):
                bindings = {effects[i].key: frozenset(slot.key for slot in programs[i][1]) for i in selected}
                bindings[leave_stack.key] = frozenset()
                conditions = tuple(rule.modes[i].condition for i in selected if rule.modes[i].condition)
                part = replace(action, action_node=EffectActionNode(ImmutableEffectToSlotMap(bindings)))
                params.update(key=f"{cast.key}:choice:{index}", action_subdefs=(part,))
                casts.append(_ConditionalCast(**params, conditions=conditions))
        elif rule.modes:
            action, = cast.action_subdefs
            leave_stack, = action.effects - set(effects)
            choices = tuple(EffectActionNode(ImmutableEffectToSlotMap({
                effect.key: frozenset(slot.key for slot in slots), leave_stack.key: frozenset(),
            })) for effect, slots in programs)
            casts = [replace(cast, action_subdefs=(replace(action, action_node=OrActionNode(choices)),))]
        if rule.kicker:
            base, = rule.program.commands
            boosted = replace(rule.program, key=f"{rule.program.key}_kicked",
                              commands=(replace(base, amount=base.amount + rule.kicker.amount_bonus),))
            effect, slots = _program(boosted)
            kicked = _spell(rule.name, rule.mana, rule.kind, (effect,), slots=slots, color=rule.color)
            kicked_cast, = kicked.abilities
            base_cost, = kicked_cast.cost_subdefs
            abilities |= {replace(kicked_cast, key=f"{cast.key}:kicked", allowed_zones=cast.allowed_zones,
                                  cost_subdefs=(replace(base_cost, mana_cost=ImmutableManaValue(rule.kicker.mana)),))}
        colors = frozenset(rule.printed_colors)
        types = card.types | {CardType.ARTIFACT} if rule.artifact else card.types
        return replace(card, abilities=abilities | set(casts), colors=colors, color_identity=colors, types=types,
                       continuous_effects=_continuous(rule))
    except ValueError as error:
        raise ValueError(f"{rule.name}: {error}") from error


@lru_cache(maxsize=1)
def _static_control_catalog():
    return immutabledict((rule.name, _build_card(rule)) for rule in RULE_CARDS)


def control_catalog() -> dict:
    """Return a fresh lookup table referencing published card definitions."""
    return dict(_static_control_catalog())
