"""Compile effect bindings and combined mana costs without mutating state."""

from __future__ import annotations
from typing import TYPE_CHECKING
from collections.abc import Iterator
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from immutabledict import immutabledict

from ..data_structs.game_action import AbilityExecutionPlan
from ..data_structs.ability import EffectSequence
from ..data_structs.action_node import ActionNodeOption, ImmutableEffectToSlotMap
from ...mana.mana_value import ManaValueBase, ManaRequirement, ImmutableManaRequirement
from ...abilities.parameter_context import ParameterContext
from ...enums import SAVariableType
from .structural_templates import prepared_effects
from .execution_cost import EXECUTION_MANA_COST_COMPILER

if TYPE_CHECKING:
    from .ability_action_gen_pipeline import ActionGenerationContextBase
    from .generation_strategy import ExecutionPlanStrategy
    from ..data_structs.ability import RuntimeSubAbility
    from ...game_state import State


_EMPTY_EFFECTS = EffectSequence(())
_EMPTY_OPTIONS = (ActionNodeOption(ImmutableEffectToSlotMap(), ImmutableManaRequirement()),)
_ZERO_X = immutabledict({SAVariableType.X: 0})


@dataclass(frozen=True)
class PreparedExecutionPlan:
    """One structural mode/payment, before its target combinations are built."""
    option: ActionNodeOption
    effects: EffectSequence
    used_slots: frozenset
    param_context: ParameterContext
    mana_solver_result: object

    def bind(self, binding):
        return AbilityExecutionPlan(self.effects, binding, self.param_context, self.mana_solver_result)


class ExecutionPlanPipelineBase(ABC):
    """!
    @brief Interface for compiling a sub-ability into concrete execution plans.
    """

    @abstractmethod
    def generate(self, ctx: ActionGenerationContextBase, subability: RuntimeSubAbility | None, strategy: ExecutionPlanStrategy, state: State) -> Iterator[AbilityExecutionPlan]:
        """!
        @brief Yield legal execution plans for the supplied sub-ability.
        """
        ...


class ExecutionPlanPipeline(ExecutionPlanPipelineBase):
    """!
    @brief Compile action-node options, mana payment, and target bindings.
    Combines the selected sub-ability with the supplied generation
    strategy and produces concrete `AbilityExecutionPlan` instances
    without mutating the game state.
    """

    def generate(self, ctx: ActionGenerationContextBase, subability: RuntimeSubAbility | None, strategy: ExecutionPlanStrategy, state: State) -> Iterator[AbilityExecutionPlan]:
        """!
        @brief Yield legal execution plans supported by this strategy.
        Builds the effective mana cost from the ability-level and
        sub-ability-level costs, resolves action-node options, finds a
        legal mana payment plan, generates target bindings, and combines
        the results into immutable execution plans.
        @param ctx Shared action-generation context.
        @param subability Sub-ability whose execution plans are generated,
               or `None` for an empty cost/effect side.
        @param strategy Strategy providing option, target, and mana
               generation behavior.
        @param state Current game state.
        @return Iterator of legal `AbilityExecutionPlan` instances.
        @throws ValueError If mana must be paid but no mana solver is
                available.
        """
        for prepared in self.prepare(ctx, subability, strategy, state):
            from game.ai.decisions.generation_candidates import target_preferences
            with target_preferences(prepared.effects):
                for binding in strategy.target_gen.generate(ctx, prepared.used_slots, state):
                    yield prepared.bind(binding)

    def prepare(self, ctx, subability, strategy, state, *, reuse=None):
        """Compile modes and mana once, shared by flat and staged generation.

        A staged frame can reuse its proven mode within the same unchanged
        owned context. This never shares a payment across states or abilities.
        """
        # Missing sub-abilities and sub-abilities without an action node
        # still produce one empty option so the rest of the pipeline can
        # treat them uniformly.
        empty: bool = subability is None or subability.action_node is None
        options = (
            _EMPTY_OPTIONS
            if empty
            else strategy.options_gen.generate(subability.action_node)
        )

        # Combine mana costs inherited from the enclosing ability with any
        # additional mana cost defined by this sub-ability.
        cost = EXECUTION_MANA_COST_COMPILER.combine(
            ctx.mana_cost if strategy.mana_solver is not None else None,
            subability.mana_cost if subability is not None else None,
        )

        x_value: int = getattr(ctx, "x_value", 0)
        param_context: ParameterContext = ParameterContext(
            _ZERO_X if type(x_value) is int and x_value == 0 else immutabledict({SAVariableType.X: x_value})
        )

        for option in options:
            if reuse is not None and option == reuse.option:
                yield reuse
                continue
            effects, used_slots = ((_EMPTY_EFFECTS, frozenset()) if empty
                                   else prepared_effects(subability, option.effects))

            mana_solver_result = None

            # Any non-empty mana requirement must be resolved before this
            # option can become a legal execution plan.
            if (cost or option.mana_req) and strategy.mana_solver is None:
                raise ValueError(
                    "A mana solver is required for this ability's mana cost."
                )

            if strategy.mana_solver is not None:
                # ManaValue may have several legal payment forms, e.g.
                # alternative life payments or variable X costs.
                # Use the same built-in expansion for borrowed immutable values
                # as for the mutable accumulator used previously.
                for symbol_requirement, life in ManaValueBase.payment_options(cost, x_value):
                    selected_life = getattr(ctx, "life_payment", None)

                    if (
                        selected_life is not None and life != selected_life
                    ) or life > ctx.ability.controller.health:
                        continue

                    requirement = ManaRequirement(option.mana_req)
                    requirement.add(symbol_requirement)

                    if not requirement:
                        from ...mana.mana_solver import ManaSolverResult

                        mana_solver_result = ManaSolverResult(
                            (),
                            state,
                            payment=None,
                            life_payment=life,
                        )
                        break

                    from ..card_effects import TapSourceEffect

                    # A source tapped by this cost cannot also produce its mana.
                    reserved = (
                        frozenset({ctx.ability.source})
                        if any(isinstance(binding.effect, TapSourceEffect)
                               for binding in effects.sequence)
                        else frozenset()
                    )

                    from .decision_abstraction.requests import ManaGenerationRequest
                    from .decision_abstraction.policies import ManaGenerationPolicy

                    request = ManaGenerationRequest(
                        state, ctx.ability.controller, requirement,
                        reserved=reserved,
                    )
                    candidate = next(iter(request.option_space(
                        ManaGenerationPolicy(strategy.mana_solver)
                    )), None)

                    if candidate is not None:
                        mana_solver_result = replace(
                            candidate,
                            life_payment=life,
                        )
                        break

                # This option cannot be paid in the current state.
                if mana_solver_result is None:
                    continue

            # Target generation is performed only for slots actually used
            # by the selected action-node option.
            if used_slots is None:
                used_slots = subability.get_used_slots_in_esmap(option.effects)
            if any(slot.slot.maximum_count_is_x for slot in used_slots):
                used_slots = frozenset(slot.with_target_count(x_value) for slot in used_slots)
            yield PreparedExecutionPlan(option, effects, frozenset(used_slots), param_context, mana_solver_result)

