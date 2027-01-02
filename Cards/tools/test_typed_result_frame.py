"""Experimental continuation layouts, cross-language descriptor and storage tests."""
from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

from rules_ir import decode_module, plan_result_layout, emit_result_layout_cpp
from rules_ir.result_layout import FrameKind, FrameSlot, TARGET_COLLECTION_SLOT


NATIVE = Path(__file__).resolve().parents[1] / "native"


def ref(name):
    return {"ref": name}


def expr(op, *args):
    return {"op": op, "args": list(args)}


def effect(amount, player=None):
    return {"do": "gain_life", "player": player or ref("controller"), "amount": amount}


def make(rows, target="none"):
    return decode_module({"schema_version": 10, "abilities": [
        {"id": "probe", "program": rows, "target": target},
    ]})[0]


def example():
    return make([
        {"let": "number", "value": 7},
        {"let": "identity", "value": ref("source")},
        {"let": "actor", "value": ref("controller")},
        {"let": "dead", "value": 99},
        {"choose": "answer", "player": ref("controller")},
        {"if": ref("answer"), "then": [
            {"if": expr("exists", ref("identity")), "then": [effect(ref("number"), ref("actor"))]},
            effect({"op": "count", "select": {"zone": "TARGETS", "bind": "member", "where": True}}),
        ]},
        {"choose": "other", "player": ref("controller")},
        {"if": ref("other"), "then": [effect(1)]},
    ], target="object_range")


class ResultLayoutTests(unittest.TestCase):
    def test_packed_layout_and_site_specific_liveness(self):
        plan = plan_result_layout(example(), target_collection_capacity=3)
        self.assertEqual([(s.slot, s.kind, s.offset, s.capacity) for s in plan.slots], [
            (0, FrameKind.INTEGER, 0, 0),
            (1, FrameKind.OBJECT, 1, 0),
            (2, FrameKind.PLAYER, 2, 0),
            (4, FrameKind.BOOLEAN, 3, 0),
            (6, FrameKind.BOOLEAN, 4, 0),
            (TARGET_COLLECTION_SLOT, FrameKind.COLLECTION, 5, 3),
        ])
        self.assertEqual(plan.word_count, 9)
        self.assertEqual(plan.payload_bytes, 72)
        self.assertEqual([(s.live_mask, s.result_slot) for s in plan.sites], [
            ((1 << TARGET_COLLECTION_SLOT) | 7, 4), (0, 6),
        ])
        self.assertEqual(plan_result_layout(example(), target_collection_capacity=3), plan)

    def test_budget_and_explicit_collection_bound(self):
        program = example()
        with self.assertRaisesRegex(ValueError, "explicit capacity"):
            plan_result_layout(program)
        for capacity in (0, True, 33, -1):
            with self.subTest(capacity=capacity), self.assertRaisesRegex(ValueError, "collection capacity"):
                plan_result_layout(program, target_collection_capacity=capacity)
        for budget in (-1, True, 129):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "word budget"):
                plan_result_layout(program, target_collection_capacity=1, word_budget=budget)
        with self.assertRaisesRegex(ValueError, "exceeds word budget"):
            plan_result_layout(program, target_collection_capacity=3, word_budget=8)
        self.assertEqual(plan_result_layout(program, target_collection_capacity=3, word_budget=9).word_count, 9)

    def test_no_persistence_means_no_payload(self):
        plan = plan_result_layout(make([
            {"let": "saved", "value": ref("source")},
            {"if": expr("exists", ref("saved")), "then": [effect(1)]},
        ]), word_budget=0)
        self.assertEqual(plan.slots, ())
        self.assertEqual(plan.sites, ())
        self.assertEqual(plan.payload_bytes, 0)

    def test_unsupported_host_specific_value_is_not_coerced(self):
        program = make([
            {"let": "saved", "value": ref("target")},
            {"choose": "answer", "player": ref("controller")},
            {"if": expr("eq", ref("saved"), ref("target")), "then": [effect(1)]},
        ], target="spell")
        with self.assertRaisesRegex(ValueError, "unsupported continuation type spell"):
            plan_result_layout(program)

    def test_emitter_rejects_noncanonical_metadata(self):
        layout = plan_result_layout(example(), target_collection_capacity=3)
        generated = emit_result_layout_cpp(layout, "class")
        self.assertIn("r1_result_class", generated)
        self.assertIn("static_assert", generated)
        with self.assertRaisesRegex(ValueError, "identifier"):
            emit_result_layout_cpp(layout, "bad;name")
        for changed in (
            replace(layout, word_count=0),
            replace(layout, slots=(replace(layout.slots[0], offset=9), *layout.slots[1:])),
            replace(layout, sites=(replace(layout.sites[0], live_mask=1 << 31), *layout.sites[1:])),
            replace(layout, sites=(replace(layout.sites[0], result_slot=0), *layout.sites[1:])),
            replace(layout, slots=(FrameSlot(0, FrameKind.INTEGER, 0, 1), *layout.slots[1:])),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                emit_result_layout_cpp(changed, "probe")


class NativeFrameTests(unittest.TestCase):
    def compiler(self):
        if os.environ.get("CXX"):
            compiler = shlex.split(os.environ["CXX"], posix=os.name != "nt")
            if os.name == "nt":
                compiler = [x.strip('"') for x in compiler]
        else:
            exe = next((p for name in ("c++", "g++", "clang++", "cl")
                        if (p := shutil.which(name))), None)
            if exe is None:
                self.skipTest("C++ compiler not available; set CXX to run native frame checks")
            compiler = [exe]
        msvc = Path(compiler[0]).name.lower() in ("cl", "cl.exe")
        return compiler, msvc

    def compile_and_run(self, source, directory, *, include_paths=()):
        compiler, msvc = self.compiler()
        output = Path(directory) / ("frame.exe" if os.name == "nt" else "frame")
        includes = (NATIVE / "rules", *include_paths)
        if msvc:
            args = ["/nologo", "/std:c++20", "/EHsc", *(f"/I{p}" for p in includes), str(source), f"/Fe:{output}"]
        else:
            args = ["-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                    *(f"-I{p}" for p in includes), str(source), "-o", str(output)]
        built = subprocess.run([*compiler, *args], cwd=directory, capture_output=True, text=True, timeout=120)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        run = subprocess.run([str(output)], cwd=directory, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_native_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            self.compile_and_run(NATIVE / "checks" / "typed_result_frame_test.cpp", directory)

    def test_python_layout_executes_in_cpp(self):
        layout = plan_result_layout(example(), target_collection_capacity=3)
        empty = plan_result_layout(make([effect(1)]))
        code = '\n'.join([
            '#include "typed_result_frame.hpp"',
            emit_result_layout_cpp(layout, "probe"),
            emit_result_layout_cpp(empty, "empty"),
            'using namespace cards::r1::results;',
            'static_assert(lexical_slots == 32 && max_collection_size == 32 && max_words == 128);',
            'static_assert(r1_result_probe.words() == 9);',
            'static_assert(r1_result_probe_sites[0].live_mask == ((Mask{1} << 32) | 7));',
            'static_assert(r1_result_probe_sites[0].result_slot == 4);',
            'static_assert(r1_result_probe_sites[1].live_mask == 0);',
            'static_assert(r1_result_empty.words() == 0 && r1_result_empty_sites.empty());',
            'int main() {',
            '    Frame<9> frame(r1_result_probe);',
            '    if (!frame.store_integer(0, 7) || !frame.store_object(1, {12, 4})',
            '        || !frame.store_player(2, {2}) || !frame.store_collection(32, {})) return 1;',
            '    auto snapshot = frame.capture(r1_result_probe_sites[0]);',
            '    if (!snapshot) return 2;',
            '    Frame<9> restored(r1_result_probe);',
            '    if (!restored.restore(*snapshot, r1_result_probe_sites[0])) return 3;',
            '    if (restored.integer(0) != 7 || restored.object(1) != ObjectHandle{12, 4}',
            '        || restored.player(2) != PlayerId{2} || !restored.collection(32)) return 4;',
            '    if (restored.initialized(4) || !restored.store_boolean(4, true)) return 5;',
            '    Frame<0> empty_frame(r1_result_empty);',
            '    return empty_frame.capture(0) ? 0 : 6;',
            '}',
        ])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "generated.cpp"
            source.write_text(code, encoding="utf-8")
            self.compile_and_run(source, directory)


if __name__ == "__main__":
    unittest.main()
