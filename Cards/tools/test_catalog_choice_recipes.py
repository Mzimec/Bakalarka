"""Contract tests for the authored entity choice table."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_catalogs as build
import catalog_choice_recipes as choices
from test_build_catalogs import make_catalogs


def action(*keys, cost_x=0, effect_x=0):
    return {"cost": {"parameters": {"x_variables": {"mapping": [["X", cost_x]]}}},
            "effect": {"parameters": {"x_variables": {"mapping": [["X", effect_x]]}},
                       "effects": [{"rule": ["test", "Effect", key]} for key in keys]}}


def rule():
    return SimpleNamespace(name="Example", id="example", modes=(
        SimpleNamespace(program=SimpleNamespace(key="draw", commands=(
            SimpleNamespace(op=SimpleNamespace(name="DRAW")),))),
        SimpleNamespace(program=SimpleNamespace(key="gain", commands=(
            SimpleNamespace(op=SimpleNamespace(name="GAIN_LIFE")),))),
    ))


@dataclass(frozen=True)
class AbilityPolicy:
    x_value: int = 0
    parameter_strategy: object = None


@dataclass(frozen=True)
class Policy:
    ability_gp: AbilityPolicy = AbilityPolicy()
    include_mana: bool = False


class Witness:
    def __init__(self, source, description):
        self.source = source
        self.description = description

    def describe(self):
        return self.description


class ExplicitXRequest:
    """Reference-shaped policy: one requested X per generated option space."""

    def __init__(self, source, *, suppress_positive=False, wrong_x=False):
        self.source = source
        self.suppress_positive = suppress_positive
        self.wrong_x = wrong_x
        self.calls = []

    def option_space(self, policy):
        x = policy.ability_gp.x_value
        self.calls.append(x)
        assert policy.ability_gp.parameter_strategy is None
        assert not policy.include_mana
        if x and self.suppress_positive:
            return ()
        actual = 0 if self.wrong_x else x
        return (Witness(self.source, action("damage", cost_x=actual, effect_x=actual)),)


class ChoiceRecipeTests(unittest.TestCase):
    def test_select_by_effect_key_not_option_order(self):
        modal = rule()
        self.assertEqual(choices.selected_key(modal, action("leave", "gain")), (2, False))
        self.assertEqual(choices.selected_key(modal, action("draw", "leave")), (1, False))
        for keys in [("leave",), ("draw", "gain")]:
            with self.assertRaisesRegex(ValueError, "unique selected mode"):
                choices.selected_key(modal, action(*keys))

    def test_variable_parameter(self):
        variable = SimpleNamespace(name="X", modes=(), program=SimpleNamespace(key="damage"))
        self.assertEqual(choices.selected_key(variable, action("damage")), (0, True))
        self.assertEqual(choices.x_binding(action("damage", cost_x=3, effect_x=3)), (3, 3))
        self.assertEqual(choices.x_binding(action("damage", cost_x=0, effect_x=3)), (3, 2))
        with self.assertRaisesRegex(ValueError, "inconsistent X"):
            choices.x_value(action("damage", cost_x=3, effect_x=1))

    def test_requests_zero_and_positive_x_explicitly(self):
        variable = SimpleNamespace(name="X", modes=(), program=SimpleNamespace(key="damage"))
        source = object()
        request = ExplicitXRequest(source)
        policy = Policy(AbilityPolicy(parameter_strategy=object()))
        recipe = (1, (), (0, 1), 2, (), {}, {})
        builder = SimpleNamespace(action=lambda option: option)
        gen = SimpleNamespace(action_recipe=lambda request, option: recipe)
        result = choices.collect_samples(variable, gen, request, builder, source, Witness, policy)
        self.assertEqual(request.calls, [0, 1])
        self.assertEqual(result, [(0, recipe, 3)])
        self.assertEqual(policy.ability_gp.x_value, 0)
        self.assertIsNotNone(policy.ability_gp.parameter_strategy)

    def test_missing_positive_x_is_not_accepted(self):
        variable = SimpleNamespace(name="X", modes=(), program=SimpleNamespace(key="damage"))
        source = object()
        request = ExplicitXRequest(source, suppress_positive=True)
        gen = SimpleNamespace(action_recipe=lambda request, option: (1, (), (0, 1), 2, (), {}, {}))
        builder = SimpleNamespace(action=lambda option: option)
        with self.assertRaisesRegex(ValueError, r"requested counts=.*1: 0"):
            choices.collect_samples(variable, gen, request, builder, source, Witness, Policy())

    def test_rejects_projection_that_drops_requested_x(self):
        variable = SimpleNamespace(name="X", modes=(), program=SimpleNamespace(key="damage"))
        source = object()
        request = ExplicitXRequest(source, wrong_x=True)
        gen = SimpleNamespace(action_recipe=lambda request, option: (1, (), (0, 1), 2, (), {}, {}))
        builder = SimpleNamespace(action=lambda option: option)
        with self.assertRaisesRegex(ValueError, "requested X=1, projected X=0"):
            choices.collect_samples(variable, gen, request, builder, source, Witness, Policy())

    def test_modal_only_requests_zero_x(self):
        source = object()
        calls = []
        def options(policy):
            calls.append(policy.ability_gp.x_value)
            return tuple(Witness(source, action(key)) for key in ("gain", "draw"))
        request = SimpleNamespace(option_space=options)
        gen = SimpleNamespace(action_recipe=lambda request, option: (1, (), (0, 1), 2, (), {}, {}))
        builder = SimpleNamespace(action=lambda option: option)
        result = choices.collect_samples(rule(), gen, request, builder, source, Witness, Policy())
        self.assertEqual(calls, [0])
        self.assertEqual([mode for mode, _, _ in result], [1, 2])

    def test_recipe_extension_uses_shared_pools(self):
        gen = SimpleNamespace()
        original = lambda *args: iter(("fixed",))
        gen.compile_actions = original
        gen.catalogue = lambda: (line for schema in (2, 3, 4)
                                 for line in gen.compile_actions(schema, None, [], None))
        gen.action_row = lambda *args: "{true, 1}"
        with patch.object(choices, "samples", return_value=[(1, (), 0), (2, (), 0)]), \
                patch.object(choices, "authored_semantics", return_value=nullcontext()):
            rows = list(choices.generate(gen, (rule(),)))
        self.assertEqual(rows.count("fixed"), 3)
        self.assertEqual(rows.count("    {CardKind::example, 1, false, 0, {true, 1}},"), 3)
        self.assertEqual(rows[-1], "#define CARDS_AUTHORED_CHOICE_RECIPES 1")
        self.assertIs(gen.compile_actions, original)

    def test_gate_requires_exact_rows_in_each_schema(self):
        cats = make_catalogs((("variable", "Variable"), ("modal", "Modal")))
        overlay = [{"id": "variable", "name": "Variable", "has_activation": False,
                    "requires_dynamic_recipe": True, "choice_modes": 0},
                   {"id": "modal", "name": "Modal", "has_activation": False,
                    "requires_dynamic_recipe": True, "choice_modes": 2}]
        source = cats["entity_catalog.inc"]
        with self.assertRaisesRegex(ValueError, "missing authored entity"):
            build.check_overlay_recipes(cats, overlay, allow_entity_choices=True)
        for schema in (2, 3, 4):
            source += f"constexpr ChoiceActionTemplate choice_v{schema}[] = {{\n"
            source += ("    {CardKind::variable, 0, true, 3, {true, 1}},\n"
                       "    {CardKind::modal, 1, false, 0, {true, 1}},\n"
                       "    {CardKind::modal, 2, false, 0, {true, 2}},\n};\n")
        cats["entity_catalog.inc"] = source + "#define CARDS_AUTHORED_CHOICE_RECIPES 1\n"
        build.check_overlay_recipes(cats, overlay, allow_entity_choices=True)
        cats["entity_catalog.inc"] = cats["entity_catalog.inc"].replace(
            "    {CardKind::modal, 2, false, 0, {true, 2}},\n", "", 1)
        with self.assertRaisesRegex(ValueError, "incomplete or reordered"):
            build.check_overlay_recipes(cats, overlay, allow_entity_choices=True)


if __name__ == "__main__":
    unittest.main()
