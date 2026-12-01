"""Reusable rule objects required by the five ANB starter decklists."""

from __future__ import annotations

from dataclasses import dataclass, replace

from game.enums import CardType, CounterType, Layer, ModifierType, ZoneType
from game.game_actions.data_structs.effect import Effect
from game.game_actions.data_structs.operation import Operation
from game.game_actions.data_structs.ability import TriggerCondition
from game.game_actions.resolution.event_bus import GameEvent
from game.game_state.modifier import Modifier, SetModifier
from game.game_state.layers import LayeredModifier
from game.operations.card_operations import MoveCardOperation, DamageCreatureOperation


def targets(context: object, key: str = "target") -> tuple[object, ...]:
    """!
    @brief Return the distinct objects in one bound target slot.
    """
    return tuple(card for group in context.targets.get(key, {}).values() for card in group)


class RuleEffect(Effect):
    """!
    @brief Adapt a pure operation generator to the declarative ability pipeline.
    """

    def __init__(
        self,
        key: str,
        generate: object,
        *,
        slot_key: str = "target",
        info: object = None,
    ) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(key)
        self.generate, self.slot_key = generate, slot_key
        self.info = info or key.replace("_", " ")

    def to_operations(self, state: object, context: object) -> object:
        """!
        @brief Generate the operations for this effect and its bound context.
        """
        yield from self.generate(state, context)

    def get_info(self) -> str:
        """!
        @brief Return a human-readable description of this effect.
        """
        return self.info


class ScryEffect(Effect):
    """Declarative library selection; execution remains in ScryOperation."""

    def __init__(self, key: str, amount: int = 1) -> None:
        super().__init__(key)
        if type(amount) is not int or amount < 1:
            raise ValueError('Scry amount must be a positive integer')
        self.amount = amount

    def to_operations(self, state: object, context: object) -> object:
        yield ScryOperation(context, self.amount)

    def get_info(self) -> str:
        return f'Scry {self.amount}.'


class EventCondition(TriggerCondition):
    """!
    @brief Evaluate a bound trigger against event-time source and controller data.
    """

    def __init__(self, predicate: object, *, looks_back: bool = False) -> None:
        """!
        @brief Initialize this object.
        """
        self.predicate = predicate
        self.looks_back_in_time = looks_back

    def matches(self, state: object, event: object) -> bool:
        """!
        @brief Check whether the supplied event satisfies this condition.
        """
        return True  # Source-aware checks are performed by matches_trigger.

    def matches_trigger(self, trigger: object, state: object) -> bool:
        """!
        @brief Evaluate the condition using the bound trigger source and event.
        """
        return self.predicate(state, trigger)


@dataclass(frozen=True)
class FormulaModifier(Modifier):
    """!
    @brief A pure, source-bound characteristic-defining integer expression.
    """

    formula: object

    @property
    def behavior(self) -> object:
        """!
        @brief Return the modifier behavior.
        """
        return ModifierType.SET

    @property
    def layer(self) -> object:
        """!
        @brief Return the continuous-effect layer.
        """
        return Layer.PT_CDA

    def for_context(self, source: object, state: object) -> object:
        """!
        @brief Bind this modifier to a concrete source and state.
        """
        return LayeredModifier(SetModifier(self.formula(state, source)), self.layer)

    def modify(self, original: object) -> object:
        """!
        @brief Apply this modifier to the current characteristic value.
        """
        raise RuntimeError("Bind a formula to its continuous effect source first.")


class ScryOperation(Operation):
    """!
    @brief Reorder a chosen prefix of a library without drawing the cards.
    """

    def __init__(self, context: object, amount: int = 1) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.amount = amount

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        player = self.context.controller
        viewed = tuple(reversed(tuple(player.deck.values())))[: self.amount]
        from game.ai.agents.decision_maker import ScryRequest
        choice = player.decision_maker.decide(ScryRequest(state, player, viewed)).value
        top, bottom = choice.top, choice.bottom
        top, bottom = tuple(top), tuple(bottom)
        if len(top + bottom) != len(viewed) or set(top + bottom) != set(viewed):
            raise ValueError("Scry must partition exactly the viewed cards.")
        remainder = [card for card in player.deck.values() if card not in viewed]
        player.deck.clear()
        player.deck.update(
            (card.key, card) for card in (*reversed(bottom), *remainder, *reversed(top))
        )
        return [
            GameEvent(
                "scry",
                self.context.source,
                player,
                {"amount": len(viewed), "top": top, "bottom": bottom},
            )
        ]


class UntapOperation(Operation):
    """!
    @brief UntapOperation executable operation.
    """
    def __init__(self, context: object, card: object) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.card = card

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        self.card.is_tapped = False
        return [GameEvent("card_untapped", self.card, self.context.controller)]


class SkipUntapOperation(Operation):
    """!
    @brief Remember the affected incarnation and the specified player's next untap.
    """

    def __init__(self, context: object, card: object, player: object) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.card, self.player = card, player

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        self.card.state.skip_untap = (self.card.zone_revision, self.player)
        return [
            GameEvent(
                "skip_next_untap", self.card, self.context.controller, {"player": self.player}
            )
        ]


class LoseLifeOperation(Operation):
    """!
    @brief LoseLifeOperation executable operation.
    """
    def __init__(self, context: object, player: object, amount: int) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.player, self.amount = player, amount

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        self.player.health -= self.amount
        return [
            GameEvent(
                "life_lost",
                self.context.source,
                self.context.controller,
                {"target_object": self.player, "amount": self.amount},
            )
        ]


class ChooseMoveOperation(Operation):
    """!
    @brief Resolve a nontargeted discard or sacrifice chosen by the affected player.
    """

    def __init__(
        self,
        context: object,
        player: object,
        amount: int,
        *,
        sacrifice: bool = False,
    ) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.player, self.amount, self.sacrifice = player, amount, sacrifice

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        if self.sacrifice:
            from helper.query_system.query import EqQuery
            from game.game_state.registers.card_register import IK_ZONE, IK_CONTROLLER, IK_TYPE
            options = state.query_cards(EqQuery(IK_ZONE, ZoneType.BATTLEFIELD)
                & EqQuery(IK_CONTROLLER, self.player) & EqQuery(IK_TYPE, CardType.CREATURE))
        else:
            options = tuple(self.player.hand.values())
        count = min(self.amount, len(options))
        from game.ai.agents.decision_maker import AbilityResolutionRequest
        request = AbilityResolutionRequest(
            state, self.player, self.context, options, count,
            "sacrifice" if self.sacrifice else "discard",
        )
        chosen = self.player.decision_maker.decide(request).value.cards
        if (
            len(chosen) != count
            or len(set(chosen)) != count
            or any(card not in options for card in chosen)
        ):
            raise ValueError("Choose the required distinct discard or sacrifice cards.")
        from game.game_actions.resolution.replacement_effects import ReplacementResolver
        from game.game_actions.resolution.operation_executor import OperationExecutor

        operations = [MoveCardOperation(self.context, card, ZoneType.GRAVEYARD) for card in chosen]
        replaced = ReplacementResolver().replace(state, operations)
        return OperationExecutor().execute_batch(state, replaced)


class FightOperation(Operation):
    """!
    @brief Assign both creatures' fight damage before either creature can die.
    """

    def __init__(
        self,
        context: object,
        first: object,
        second: object,
        *,
        one_way: bool = False,
    ) -> None:
        """!
        @brief Initialize this object.
        """
        super().__init__(context)
        self.first, self.second, self.one_way = first, second, one_way

    def execute(self, state: object) -> list[object]:
        """!
        @brief Apply this executable object to the supplied game state.
        """
        if self.first is self.context.source and not self.context.matches_source_incarnation():
            return []
        if any(
            card.get_zone() != ZoneType.BATTLEFIELD or not card.is_type(state, CardType.CREATURE)
            for card in (self.first, self.second)
        ):
            return []
        from game.game_actions.resolution.replacement_effects import ReplacementResolver
        from game.game_actions.resolution.operation_executor import OperationExecutor

        pairs = [(self.first, self.second)]
        if not self.one_way:
            pairs.append((self.second, self.first))
        operations = [
            DamageCreatureOperation(
                replace(
                    self.context,
                    source=source,
                    controller=source.get_controller(state),
                    # The creature deals the damage from its current incarnation.
                    source_revision=None,
                    source_last_known=None,
                ),
                target,
                max(0, source.get_power(state)),
            )
            for source, target in pairs
        ]
        return OperationExecutor().execute_batch(
            state, ReplacementResolver().replace(state, operations)
        )


def is_death(event: object) -> bool:
    """!
    @brief is_death helper.
    """
    return (
        event.key == "card_moved"
        and event.payload.get("from") == "BATTLEFIELD"
        and event.payload.get("to") == "GRAVEYARD"
        and CardType.CREATURE in event.payload["last_known"].types
    )


def lost_life_this_turn(state: object, player: object) -> bool:
    """!
    @brief lost_life_this_turn helper.
    """
    if getattr(state, "_history_turn", None) != state.turn.number:
        return False
    history = getattr(state, "turn_history", None)
    if history is not None:
        return history.lost_life(player)
    return any(
        event.key in {"damage_dealt", "life_lost", "life_paid"}
        and event.payload.get("amount", 0) > 0
        and (event.key != "damage_dealt" or event.payload.get("life_loss", 0) > 0)
        and (
            event.payload.get("target_object") is player
            or (event.key == "life_paid" and event.controller is player)
        )
        for event in getattr(state, "turn_events", ())
    )
