"""Compiler-only regression tests for bounded typed local result bindings."""
from dataclasses import replace
import unittest

from catalog_compiler import ir
from catalog_compiler.lower import program_literals
from rules_ir.legacy_adapter import Translator, Unsupported


def store(slot=0, **changes):
    return replace(ir.Command(
        ir.Op.STORE_SCALAR, result_slot=slot,
        amount_expr=ir.ScalarExpr("count", count=ir.CountSelector()),
    ), **changes)


def use(slot=0, **changes):
    return replace(ir.Command(
        ir.Op.GAIN_LIFE, amount_expr=ir.ScalarExpr("result", slot=slot),
    ), **changes)


class ScalarFrameTests(unittest.TestCase):
    def assert_rejected_by_both(self, commands, reason):
        program = ir.Program("synthetic", tuple(commands))
        with self.assertRaisesRegex(ValueError, reason):
            ir.validate_scalar_frame(program.commands, program.target, "spell")
        output = []
        with self.assertRaisesRegex(ValueError, reason):
            program_literals(program, output, "fixture")
        self.assertEqual(output, [], "invalid input reached native code generation")
        with self.assertRaisesRegex(Unsupported, reason):
            Translator().body(program)

    def test_dependency_plan(self):
        comparison = ir.Predicate.compare(
            ir.PredicateField.CONTROLLER_LIFE, ir.Comparison.AT_LEAST, 1
        )
        commands = (
            store(7), store(2),
            use(7, condition=comparison),
            ir.Command(ir.Op.ADJUST_STATS, duration=ir.Duration.UNTIL_CLEANUP,
                       amount_expr=ir.ScalarExpr("result", slot=2),
                       toughness_expr=ir.ScalarExpr("result", slot=7, multiplier=2)),
        )
        plan = ir.validate_scalar_frame(commands, None, "spell")
        self.assertEqual([(b.slot, b.producer_index, b.readers) for b in plan], [
            (2, 1, (ir.ScalarUse(3, "amount_expr"),)),
            (7, 0, (ir.ScalarUse(2, "amount_expr"), ir.ScalarUse(3, "toughness_expr"))),
        ])
        self.assertEqual(ir.validate_scalar_frame(commands, None, "spell"), plan)
        self.assertTrue(program_literals(ir.Program("fixture", commands), [], "fixture"))
        self.assertTrue(Translator().body(ir.Program("fixture", commands)))

    def test_unexpected_slot_does_not_bypass_validation(self):
        for slot in (0, 7, 8, -2, False, -1.0, None):
            with self.subTest(slot=slot):
                self.assert_rejected_by_both(
                    (ir.Command(ir.Op.GAIN_LIFE, amount=1, result_slot=slot),),
                    r"result slot",
                )

    def test_invalid_result_shape(self):
        base = ir.ScalarExpr("result", slot=0)
        for expr, reason in (
            (replace(base, slot=True), "result slot"),
            (replace(base, slot=-1), "result slot"),
            (replace(base, slot=8), "result slot"),
            (replace(base, multiplier=17), "multiplier"),
            (replace(base, multiplier=True), "multiplier"),
            (replace(base, count=ir.CountSelector()), "count selector"),
            (replace(base, condition=ir.Predicate(ir.PredicateOp.COMPARE)), "condition"),
            (replace(base, when_true=2), "conditional"),
            (replace(base, minimum_zero=1), "minimum_zero"),
        ):
            with self.subTest(expr=expr):
                self.assert_rejected_by_both((store(), use(amount_expr=expr)), reason)

    def test_invalid_frame(self):
        for commands, reason in (
            ((use(), store()), "read before store"),
            ((store(), store(), use()), "duplicate scalar store"),
            ((store(),), "unused stored scalar"),
            ((store(), ir.Command(ir.Op.SCRY, amount=1), use()), "cannot cross"),
            ((store(delay="EXILE"), use()), "invalid or duplicate scalar store"),
            ((store(search=ir.LibrarySearch()), use()), "invalid or duplicate scalar store"),
            ((store(), use(amount=2)), "conflicting"),
            ((store(), ir.Command(ir.Op.TAP, amount_expr=ir.ScalarExpr("result", slot=0))),
             "dynamic scalar unsupported"),
        ):
            with self.subTest(commands=commands):
                self.assert_rejected_by_both(commands, reason)

    def test_invalid_non_result_expressions(self):
        for expr, reason in (
            (ir.ScalarExpr("unknown"), "scalar kind"),
            (ir.ScalarExpr("count"), "count selector"),
            (ir.ScalarExpr("count", count=ir.CountSelector(), slot=0), "result slot"),
            (ir.ScalarExpr("conditional"), "condition"),
            (ir.ScalarExpr("source_power", when_false=2), "conditional"),
        ):
            with self.subTest(expr=expr):
                self.assert_rejected_by_both(
                    (ir.Command(ir.Op.GAIN_LIFE, amount_expr=expr),), reason
                )

    def test_alternative_binding_forms_cannot_bypass_decoder(self):
        expr = ir.ScalarExpr("count", count=ir.CountSelector())
        base = ir.Program("synthetic", (ir.Command(ir.Op.GAIN_LIFE, amount_expr=expr),),
                          target=ir.Target.CREATURE)
        for kwargs, role in (
            ({"target_optional": True}, "spell"),
            ({"target_range": (1, 2)}, "spell"),
            ({"target_maximum_is_x": True}, "spell"),
            ({"second_target": ir.Target.CREATURE}, "spell"),
            ({}, "mode"),
        ):
            with self.subTest(kwargs=kwargs, role=role):
                program = replace(base, **kwargs)
                output = []
                with self.assertRaisesRegex(ValueError, "ordinary fixed bindings"):
                    ir.validate_scalar_program(program, role)
                with self.assertRaisesRegex(ValueError, "ordinary fixed bindings"):
                    program_literals(program, output, "probe", role=role)
                self.assertEqual(output, [])
                with self.assertRaisesRegex(Unsupported, "ordinary fixed bindings"):
                    Translator().body(program, role=role)

    def test_bindings_are_local_to_each_program(self):
        self.assertTrue(ir.validate_scalar_frame((store(), use()), None, "spell"))
        self.assertEqual(ir.validate_scalar_frame((ir.Command(ir.Op.GAIN_LIFE, amount=1),), None, "spell"), ())
        self.assert_rejected_by_both((use(),), "read before store")
        with self.assertRaisesRegex(ValueError, "nonmodal"):
            ir.validate_scalar_frame((store(), use()), None, "mode")


if __name__ == "__main__":
    unittest.main()
