"""Regression checks for composition in the native command code generator.

These tests use synthetic IR rather than a card catalogue. The optional native
check compiles the emitted constexpr code against the project's real headers.
"""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.lower import program_literals


NATIVE = Path(__file__).resolve().parents[1] / "native"


def generate_probe():
    condition = ir.Predicate.compare(
        ir.PredicateField.CONTROLLER_LIFE, ir.Comparison.AT_LEAST, 5
    )
    count = ir.ScalarExpr("count", count=ir.CountSelector())
    program = ir.Program("codegen_probe", (
        ir.Command(ir.Op.GAIN_LIFE, amount=2),
        ir.Command(ir.Op.GAIN_LIFE, amount_expr=count),
        ir.Command(ir.Op.GAIN_LIFE, amount=3, condition=condition),
        ir.Command(ir.Op.GAIN_LIFE, amount_expr=count, condition=condition),
        ir.Command(ir.Op.ADJUST_STATS, duration=ir.Duration.UNTIL_CLEANUP,
                   amount_expr=count, toughness_expr=count, condition=condition),
    ))
    dependencies = []
    literals = program_literals(program, dependencies, "probe")
    return dependencies, literals


class CommandCodegenTests(unittest.TestCase):
    def test_composed_assignment_is_one_initializer(self):
        _, literals = generate_probe()
        self.assertNotIn("[]", literals[0])
        self.assertEqual(literals[1].count("Command step"), 1)
        self.assertEqual(literals[2].count("Command step"), 1)
        self.assertEqual(literals[3].count("Command step"), 1)
        self.assertIn("step.amount_expr = &probe_3_amount", literals[3])
        self.assertIn("step.condition = &probe_3_condition", literals[3])
        self.assertEqual(literals[4].count("Command step"), 1)
        self.assertIn("step.toughness_expr = &probe_4_toughness", literals[4])

    def test_native_constexpr_initializers(self):
        # CXX may contain compiler flags (CCache, compiler target, etc.).
        # Use the platform's C++ compiler, if available.
        if os.environ.get("CXX"):
            compiler = shlex.split(os.environ["CXX"], posix=os.name != "nt")
        else:
            executable = next((p for name in ("c++", "g++", "clang++", "cl")
                               if (p := shutil.which(name))), None)
            if executable is None:
                self.skipTest("C++ compiler not available; set CXX to run native codegen check")
            compiler = [executable]
        dependencies, literals = generate_probe()
        source = '\n'.join([
            '#include "card_rules.hpp"',
            'namespace cards::command_codegen_probe {',
            *dependencies,
            'inline constexpr Command commands[] = {' + ',\n'.join(literals) + '};',
            'static_assert(commands[0].amount == 2 && !commands[0].condition && !commands[0].amount_expr);',
            'static_assert(commands[1].amount == 0 && commands[1].amount_expr == &probe_1_amount);',
            'static_assert(commands[2].amount == 3 && commands[2].condition == &probe_2_condition);',
            'static_assert(commands[3].amount == 0 && commands[3].amount_expr == &probe_3_amount);',
            'static_assert(commands[3].condition == &probe_3_condition);',
            'static_assert(commands[3].op == Op::gain_life);',
            'static_assert(commands[4].op == Op::modify_self);',
            'static_assert(commands[4].amount == 0 && commands[4].toughness_delta == 0);',
            'static_assert(commands[4].amount_expr == &probe_4_amount);',
            'static_assert(commands[4].toughness_expr == &probe_4_toughness);',
            'static_assert(commands[4].condition == &probe_4_condition);',
            '}',
        ])
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "probe.cpp"
            probe.write_text(source, encoding="utf-8")
            includes = [NATIVE, NATIVE / "rules", NATIVE / "api", NATIVE / "engine"]
            if Path(compiler[0]).name.lower() in ("cl", "cl.exe"):
                flags = ["/nologo", "/std:c++20", "/Zs", *(f"/I{d}" for d in includes)]
            else:
                flags = ["-std=c++20", "-fsyntax-only", *(f"-I{d}" for d in includes)]
            result = subprocess.run([*compiler, *flags, str(probe)],
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
