"""Generate selected-program entity recipes using the existing reference projector.

Only the schema-2 authored X/choose-one subset is enabled. No legacy pooled
recipe or compound/draft ability is synthesized.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace


def selected_key(rule, action):
    """Match the actual projected effect program, not option enumeration order."""
    keys = [effect["rule"][-1] for effect in action["effect"]["effects"]]
    if rule.modes:
        selected = [i for i, mode in enumerate(rule.modes, 1) if mode.program.key in keys]
        if len(selected) != 1:
            raise ValueError(f"{rule.name}: cannot identify unique selected mode")
        return selected[0], False
    if rule.program.key not in keys:
        raise ValueError(f"{rule.name}: expected variable program missing")
    return 0, True


def x_binding(action):
    """Distinguish a selected X from the default zero in the other role."""
    values = [[number for _, number in action[section]["parameters"]["x_variables"]["mapping"]]
              for section in ("cost", "effect")]
    flat = [number for role in values for number in role]
    if any(type(number) is not int or number < 0 for number in flat) or len(set(flat) - {0}) > 1:
        raise ValueError("inconsistent X bindings in projected action")
    return max(flat, default=0), sum(1 << role for role, numbers in enumerate(values) if any(numbers))


def x_value(action):
    return x_binding(action)[0]


@contextmanager
def authored_semantics(rules):
    """Supply reviewed semantic nodes for two typed reference effects.

    Scope the adapter to authored program keys and to this isolated compiler
    invocation. Existing reference definitions/feature rows are untouched.
    """
    from game.cards.control_cards import _GainLife, _VariableDamageEffect
    from game.ai.evaluation.semantic_encoding import CardSemanticEncoder, node

    keys = {program.key for rule in rules
            for program in ([mode.program for mode in rule.modes] if rule.modes else [rule.program])}
    original = CardSemanticEncoder.effect

    def effect(self, item):
        if getattr(item, "key", None) in keys:
            if type(item) is _VariableDamageEffect:
                # The amount is the fixed base; the selected X is an argument.
                return node("damage", amount=item.amount, recipient="target")
            if type(item) is _GainLife and item.source_amount is None:
                return node("gain_life", amount=item.amount, recipient="controller")
        return original(self, item)

    CardSemanticEncoder.effect = effect
    try:
        yield
    finally:
        CardSemanticEncoder.effect = original


def samples(rule, gen):
    from native.tools.catalog.generate_encoder_catalog import COLORS, POLICY
    from game.ai.decisions.search_actions import PlayerActionBuilder
    from game.enums import TurnPhase, ZoneType
    from game.game_actions.data_structs.game_action import AbilityAction
    from game.game_actions.generation.decision_abstraction.requests import PriorityDecisionRequest

    state, player = gen.fixture(TurnPhase.PRECOMBAT_MAIN)
    source = gen.add(state, rule.name, ZoneType.HAND)
    # Use the same target witnesses as the existing reference probe.
    gen.add(state, "Nest Robber", ZoneType.BATTLEFIELD)
    gen.add(state, "Sworn Guardian", ZoneType.BATTLEFIELD, 1)
    gen.add(state, "Shock", ZoneType.HAND)
    player.mana_pool.add({color: 12 for color in COLORS})
    request = PriorityDecisionRequest(state, player)
    builder = PlayerActionBuilder(request)
    return collect_samples(rule, gen, request, builder, source, AbilityAction, POLICY)


def collect_samples(rule, gen, request, builder, source, action_type, policy):
    """Probe explicit parameter proposals; the reference policy is not exhaustive in X."""
    found, x_roles = {}, 0
    requested_values = (0,) if rule.modes else (0, 1)
    witnesses = {x: 0 for x in requested_values}
    for requested_x in requested_values:
        selected_policy = replace(
            policy, ability_gp=replace(policy.ability_gp, x_value=requested_x,
                                       parameter_strategy=None))
        for option in request.option_space(selected_policy):
            if type(option) is not action_type or option.source is not source:
                continue
            description = builder.action(option).describe()
            mode, variable = selected_key(rule, description)
            x, roles = x_binding(description)
            if x != requested_x:
                raise ValueError(f"{rule.name}: requested X={requested_x}, projected X={x}")
            witnesses[requested_x] += 1
            if x:
                if not variable:
                    raise ValueError(f"{rule.name}: unexpected X on modal spell")
                if x_roles and x_roles != roles:
                    raise ValueError(f"{rule.name}: inconsistent X roles across witnesses")
                x_roles = roles
                continue
            # All zero-X witnesses for a mode must have identical semantic/binding
            # templates. Targets themselves are bound at runtime.
            projected = gen.action_recipe(request, option)
            recipe_identity = projected[:5]
            if mode in found:
                if found[mode][0] != recipe_identity:
                    raise ValueError(f"{rule.name}: choice recipe depends on target")
            else:
                found[mode] = (recipe_identity, projected)
    expected = set(range(1, len(rule.modes) + 1)) if rule.modes else {0}
    if set(found) != expected or (not rule.modes and not x_roles):
        raise ValueError(f"{rule.name}: incomplete mode/X witnesses; "
                         f"requested counts={witnesses}, modes={sorted(found)}, "
                         f"expected modes={sorted(expected)}, X roles={x_roles}")
    if not rule.modes and any(role not in found[0][1][2] for role in range(2) if x_roles & (1 << role)):
        raise ValueError(f"{rule.name}: missing X parameter arguments")
    return [(mode, found[mode][1], x_roles) for mode in sorted(found)]


def supports_entity_choices(rule):
    """Static choice subset only; actual menu/feature witnesses are separate."""
    return not getattr(rule, "modes", ()) or all(
        len(mode.program.commands) == 1
        and mode.program.commands[0].op.name in ("DRAW", "GAIN_LIFE", "DAMAGE")
        for mode in rule.modes)


def generate(gen, rules):
    """Extend the reference generator while retaining its shared bundle pools."""
    for rule in rules:
        if not supports_entity_choices(rule):
            raise ValueError(f"{rule.name}: entity choices currently require single draw/life/damage modes")
    original = gen.compile_actions

    def compile_actions(schema, semantics, bindings, tactics):
        yield from original(schema, semantics, bindings, tactics)
        yield f"constexpr ChoiceActionTemplate choice_v{schema}[] = {{"
        for rule in rules:
            for mode, result, x_roles in samples(rule, gen):
                if not rule.modes and not result[2]:
                    raise ValueError(f"{rule.name}: X recipe has no parameter row")
                recipe = gen.action_row(schema, result, semantics, bindings, tactics)
                variable = "true" if not rule.modes else "false"
                yield f"    {{CardKind::{rule.id}, {mode}, {variable}, {x_roles}, {recipe}}},"
        yield "};"

    gen.compile_actions = compile_actions
    try:
        with authored_semantics(rules):
            yield from gen.catalogue()
        yield "#define CARDS_AUTHORED_CHOICE_RECIPES 1"
    finally:
        gen.compile_actions = original
