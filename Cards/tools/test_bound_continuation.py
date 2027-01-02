"""Cross-language checks for experimental suspension-site metadata."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from rules_ir import (
    analyze_bindings, compile_program, emit_continuation_cpp, plan_continuations,
)
from rules_ir.bytecode import Instruction, validate_suspension_offsets
import test_typed_result_frame as frame_tests

make, ref, expr, effect = (frame_tests.make, frame_tests.ref,
                          frame_tests.expr, frame_tests.effect)


def choice(kind="scry"):
    return {"do": kind, "player": ref("controller"), "amount": 1}


def binary(name):
    return {"choose": name, "player": ref("controller")}


def probe():
    return make([
        {"let": "saved", "value": expr("add", 2, 5)},
        {"if": expr("eq", 2, 2), "then": [
            choice(),
            {"if": False, "then": [choice("discard")], "else": [binary("answer")]},
        ], "else": [choice()]},
        effect({"op": "count", "select": {"zone": "BATTLEFIELD", "bind": "x", "where": True}}),
        effect(ref("saved")),
        choice(),
    ])


class OffsetTests(unittest.TestCase):
    def test_nested_paths_and_main_boundary(self):
        program = probe()
        code = compile_program(program)
        plan = plan_continuations(program)
        self.assertEqual([s.offset.path for s in plan.sites], [
            (1, 1, 0), (1, 1, 1, 1, 0), (1, 1, 1, 2, 0), (1, 2, 0), (4,),
        ])
        self.assertEqual([s.offset.kind for s in plan.sites], [
            "scry", "discard", "binary", "scry", "scry",
        ])
        self.assertEqual([s.frame.live_mask for s in plan.sites], [1, 1, 1, 1, 0])
        self.assertEqual([s.frame.result_slot for s in plan.sites], [None, None, 1, None, None])
        self.assertEqual([s.offset.choice_pc for s in plan.sites],
                         [i for i, op in enumerate(code.instructions) if op.op == "choice"])
        self.assertTrue(all(s.offset.resume_pc == s.offset.choice_pc + 1 for s in plan.sites))
        self.assertEqual(code.instructions[plan.main_size - 1].op, "halt")
        self.assertEqual(plan.sites[-1].offset.resume_pc, plan.main_size - 1)
        self.assertGreater(len(code.instructions), plan.main_size)
        self.assertTrue(all(q.predicate >= plan.main_size for q in code.queries))

    def test_all_choice_operand_forms(self):
        p = make([binary("a"), choice(), {
            "do": "search_library", "player": ref("controller"),
            "selection": {"maximum": 1, "destination": "HAND"},
        }, {
            "do": "search_library", "player": ref("controller"),
            "selection": {"maximum": 2, "destination": "HAND"},
        }])
        offsets = compile_program(p).suspensions
        self.assertEqual([(o.kind, o.operand) for o in offsets], [
            ("binary", 0), ("scry", 0), ("library_search", 0), ("library_search", 1),
        ])

    def test_validation_rejects_malformed_offsets(self):
        p = probe()
        c, b = compile_program(p), analyze_bindings(p)
        first, *rest = c.suspensions
        for bad in (
            replace(c, suspensions=tuple(rest)),
            replace(c, suspensions=(replace(first, path=(99,)), *rest)),
            replace(c, suspensions=(replace(first, resume_pc=first.choice_pc), *rest)),
            replace(c, suspensions=(replace(first, operand=17), *rest)),
            replace(c, suspensions=tuple(reversed(c.suspensions))),
            replace(c, can_suspend=False),
            replace(c, instructions=(*c.instructions, Instruction("choice", "scry"))),
            replace(c, instructions=(*c.instructions, Instruction("halt"))),
        ):
            with self.subTest(bad=bad.suspensions), self.assertRaises(ValueError):
                validate_suspension_offsets(bad, b)

    def test_identity_changes_with_contents_not_just_name(self):
        first = plan_continuations(make([choice(), effect(1)]))
        same = plan_continuations(make([choice(), effect(expr("add", 0, 1))]))
        other = plan_continuations(make([choice(), effect(2)]))
        renamed = plan_continuations(replace(make([choice(), effect(1)]), id="other"))
        self.assertEqual(first, same)
        self.assertEqual(first.layout, other.layout)
        self.assertEqual(first.sites, other.sites)
        self.assertNotEqual(first.identity, other.identity)
        self.assertNotEqual(first.identity, renamed.identity)
        self.assertEqual(first, plan_continuations(make([choice(), effect(1)])))
        empty = plan_continuations(make([effect(1)]))
        self.assertEqual(empty.sites, ())
        self.assertEqual(empty.layout.word_count, 0)

    def test_installed_backend_still_rejects_unsupported_continuations(self):
        with self.assertRaisesRegex(ValueError, "target collection across choice"):
            plan_continuations(frame_tests.example(), target_collection_capacity=3)
        with self.assertRaisesRegex(ValueError, "object local across choice"):
            plan_continuations(make([{"let": "saved", "value": ref("source")}, choice()]))


class NativeContinuationTests(unittest.TestCase):
    compiler = frame_tests.NativeFrameTests.compiler
    compile_and_run = frame_tests.NativeFrameTests.compile_and_run

    def test_generated_descriptors_and_bound_resume(self):
        p = probe()
        q = replace(p, id="other")
        empty = replace(make([effect(1)]), id="empty")
        code = "\n".join([
            '#include "bound_continuation.hpp"',
            emit_continuation_cpp(p),
            emit_continuation_cpp(q),
            emit_continuation_cpp(empty),
            'using namespace cards::r1::results;',
            'static_assert(r1_result_probe_program.sites.size() == 5);',
            'static_assert(r1_result_probe_program.identity != r1_result_other_program.identity);',
            'static_assert(r1_result_empty_program.sites.empty());',
            'int main() {',
            '    auto program = r1_result_probe_program;',
            '    auto sites = program.sites;',
            '    Frame<2> frame(r1_result_probe);',
            '    if (!frame.store_integer(0, 7)) return 1;',
            '    auto saved = capture_continuation(frame, program, 0, sites[0].choice_pc);',
            '    if (!saved) return 2;',
            '    if (capture_continuation(frame, program, 0, sites[1].choice_pc)) return 3;',
            '    if (capture_continuation(frame, program, 5, 0)) return 4;',
            '    if (!frame.store_integer(0, 99)) return 5;',
            '    if (resume_continuation(frame, program, 1, sites[1].resume_pc, *saved)) return 6;',
            '    if (resume_continuation(frame, r1_result_other_program, 0, sites[0].resume_pc, *saved)) return 7;',
            '    if (resume_continuation(frame, program, 0, sites[1].resume_pc, *saved)) return 8;',
            '    auto corrupt = *saved; corrupt.resume_pc = sites[1].resume_pc;',
            '    if (resume_continuation(frame, program, 0, sites[0].resume_pc, corrupt)) return 9;',
            '    corrupt = *saved; corrupt.image.words[0] = 9999999;',
            '    if (resume_continuation(frame, program, 0, sites[0].resume_pc, corrupt)) return 10;',
            '    if (resume_continuation(frame, program, 0, sites[0].resume_pc, *saved, false)) return 11;',
            '    if (frame.integer(0) != 99) return 12;',
            '    if (!resume_continuation(frame, program, 0, sites[0].resume_pc, *saved)) return 13;',
            '    if (frame.integer(0) != 7) return 14;',
            '    auto binary = capture_continuation(frame, program, 2, sites[2].choice_pc);',
            '    if (!binary) return 15;',
            '    if (resume_continuation(frame, program, 2, sites[2].resume_pc, *binary)) return 16;',
            '    if (!resume_continuation(frame, program, 2, sites[2].resume_pc, *binary, false)) return 17;',
            '    if (frame.boolean(1) != false || frame.integer(0) != 7) return 18;',
            '    auto last = capture_continuation(frame, program, 4, sites[4].choice_pc);',
            '    if (!last || !resume_continuation(frame, program, 4, sites[4].resume_pc, *last)) return 19;',
            '    if (frame.initialized(0) || frame.initialized(1)) return 20;',
            '    if (capture_continuation(frame, program, 0, sites[0].choice_pc)) return 21;',
            '    auto bad_program = program; bad_program.main_size = 1;',
            '    if (bad_program.valid_for(frame.layout())) return 22;',
            '    bad_program = program; bad_program.layout_fingerprint ^= 1;',
            '    if (bad_program.valid_for(frame.layout())) return 23;',
            '    std::array<ResumeSite, 2> bad_sites{sites[1], sites[0]};',
            '    bad_program = program; bad_program.sites = bad_sites;',
            '    if (bad_program.valid_for(frame.layout())) return 24;',
            '    return 0;',
            '}',
        ])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bound.cpp"
            source.write_text(code, encoding="utf-8")
            self.compile_and_run(source, directory)


if __name__ == "__main__":
    unittest.main()
