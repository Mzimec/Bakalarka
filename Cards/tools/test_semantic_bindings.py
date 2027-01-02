"""Typed slot, query and suspension analysis on synthetic semantic programs."""
from dataclasses import replace
import unittest

from rules_ir import BindingError, analyze_bindings, compile_program, decode_module, semantic_graph
from rules_ir.semantic import Node, Program, Type


def ref(name):
    return {"ref": name}


def expr(op, *args):
    return {"op": op, "args": list(args)}


def effect(amount):
    return {"do": "gain_life", "player": ref("controller"), "amount": amount}


def query(zone="BATTLEFIELD", bind="member", where=True):
    return {"zone": zone, "bind": bind, "where": where}


def make(rows, target="none"):
    return decode_module({"schema_version": 10, "abilities": [
        {"id": "probe", "program": rows, "target": target},
    ]})[0]


def change(program, path, transform):
    def rewrite(node, remaining):
        if not remaining:
            return transform(node)
        i, *rest = remaining
        args = list(node.args)
        args[i] = rewrite(args[i], rest)
        return replace(node, args=tuple(args))
    return replace(program, body=rewrite(program.body, list(path)))


class SemanticBindingTests(unittest.TestCase):
    def reject(self, program, message):
        for backend in (analyze_bindings, compile_program, semantic_graph):
            with self.subTest(backend=backend.__name__), self.assertRaisesRegex(BindingError, message):
                backend(program)

    def test_collection_and_live_binding_plan(self):
        def fixture(identity, member, narrowed):
            return make([
                {"let": identity, "value": ref("source")},
                effect({"op": "sum", "select": query(bind=member, where=expr("ne", ref(member), ref(identity))),
                        "value": {"op": "if_live", "object": ref(member), "zone": "BATTLEFIELD",
                                  "bind": narrowed, "then": expr("power", ref(narrowed)), "else": 0}}),
            ])
        a, b = fixture("saved", "item", "live"), fixture("alias", "other", "narrowed")
        plan = analyze_bindings(a)
        self.assertEqual(plan, analyze_bindings(b))
        self.assertEqual(semantic_graph(a), semantic_graph(b))
        self.assertEqual(compile_program(a), compile_program(b))
        self.assertEqual([(x.slot, x.kind, x.type, len(x.readers)) for x in plan.bindings], [
            (0, "let", Type.OBJECT_REF, 1),
            (1, "query_bind", Type.PERMANENT, 2),
            (2, "live_bind", Type.PERMANENT, 1),
        ])
        self.assertEqual([(q.zone, q.member_slot) for q in plan.collections], [("BATTLEFIELD", 1)])
        graph = semantic_graph(a)
        self.assertEqual(sum(e["role"] == "binding" for e in graph["edges"]), 4)
        self.assertFalse(plan.suspensions)

    def test_direct_unbound_and_wrong_types(self):
        p = make([{"let": "value", "value": 2}, effect(ref("value"))])
        self.reject(change(p, (1, 1), lambda n: replace(n, value=1)), "outside frame")
        self.reject(change(p, (1, 1), lambda n: replace(n, type=Type.PLAYER)), "type mismatch")
        self.reject(change(p, (1, 1), lambda n: replace(n, value=True)), "outside frame")
        self.reject(replace(p, body=replace(p.body, args=tuple(reversed(p.body.args)))), "not in scope")
        self.reject(change(p, (0, 0), lambda _: Node("local", Type.INT, value=0)), "not in scope")
        self.reject(replace(p, locals=2), "undeclared slots")
        self.reject(replace(p, locals=True), "frame size")

    def test_branch_local_and_duplicate_slot(self):
        p = make([{"if": True, "then": [{"let": "x", "value": 1}],
                   "else": [{"let": "x", "value": 2}]}, effect(1)])
        self.reject(change(p, (0, 2, 0), lambda n: replace(n, value=0)), "duplicate lexical slot")
        self.reject(change(p, (1, 1), lambda _: Node("local", Type.INT, value=0)), "not in scope")
        self.reject(change(p, (0, 2, 0, 0), lambda _: Node("local", Type.INT, value=0)), "not in scope")

    def test_query_local_cannot_escape_collection(self):
        p = make([effect({"op": "count", "select": query()}), effect(1)])
        self.reject(change(p, (1, 1), lambda _: Node("local", Type.PERMANENT, value=0)), "not in scope")
        self.reject(change(p, (0, 1, 0, 0), lambda n: replace(n, type=Type.OBJECT)), "query_bind")
        self.reject(change(p, (0, 1, 0), lambda n: replace(n, value="TARGETS")), "target collection")
        selector = p.body.args[0].args[1].args[0]
        self.reject(change(p, (0, 1), lambda _: selector), "collection used outside")
        batch = make([{"do": "add_counters", "select": query(), "amount": 1}])
        self.reject(change(batch, (0, 2), lambda _: Node("local", Type.PERMANENT, value=0)), "not in scope")

    def test_live_binding_does_not_escape_failure_branch(self):
        p = make([effect({"op": "if_live", "object": ref("source"), "zone": "BATTLEFIELD",
                          "bind": "live", "then": expr("power", ref("live")), "else": 0})])
        invalid = Node("power", Type.INT, (Node("local", Type.PERMANENT, value=0),))
        self.reject(change(p, (0, 1, 3), lambda _: invalid), "not in scope")
        self.reject(change(p, (0, 1, 1), lambda n: replace(n, type=Type.OBJECT_REF)), "live_bind")
        self.reject(change(p, (0, 1, 0), lambda n: replace(n, type=Type.PERMANENT)), "context source")

    def test_choice_liveness_is_branch_sensitive(self):
        p = make([
            {"let": "number", "value": 5},
            {"let": "identity", "value": ref("source")},
            {"if": expr("exists", ref("source")),
             "then": [{"choose": "answer", "player": ref("controller")},
                      {"if": ref("answer"), "then": [effect(ref("number"))]}],
             "else": [effect(expr("if", expr("exists", ref("identity")), 1, 0))]},
        ])
        plan = analyze_bindings(p)
        self.assertEqual(len(plan.suspensions), 1)
        suspension = plan.suspensions[0]
        self.assertEqual(suspension.live_slots, (0,))
        self.assertEqual(suspension.result_slot, 2)
        self.assertFalse(suspension.target_collection_live)
        # Analysis is diagnostic only: a dead identity still does not override
        # the current native frame's conservative restriction.
        with self.assertRaisesRegex(ValueError, "object local across choice"):
            compile_program(p)

    def test_choice_result_is_defined_on_resume(self):
        p = make([
            {"choose": "first", "player": ref("controller")},
            {"choose": "second", "player": ref("controller")},
            {"if": expr("and", ref("first"), ref("second")), "then": [effect(1)]},
        ])
        plan = analyze_bindings(p)
        self.assertEqual([(s.live_slots, s.result_slot) for s in plan.suspensions],
                         [((), 0), ((0,), 1)])
        self.assertTrue(compile_program(p).can_suspend)

    def test_collection_liveness_is_explicit(self):
        p = make([
            {"choose": "first", "player": ref("controller")},
            effect({"op": "count", "select": query("TARGETS")}),
            {"choose": "second", "player": ref("controller")},
            effect(1),
        ], target="object_range")
        plan = analyze_bindings(p)
        self.assertEqual([s.target_collection_live for s in plan.suspensions], [True, False])
        self.assertEqual([s.live_slots for s in plan.suspensions], [(), ()])
        with self.assertRaisesRegex(ValueError, "target collection across choice"):
            compile_program(p)

    def test_direct_nested_collection_limit_and_suspension_scope(self):
        p = make([effect({"op": "count", "select": query(
            bind="outer", where=expr("gt", {"op": "count", "select": query(
                bind="inner")}, 0))})])
        third = Node("count", Type.INT, (Node("select", Type.QUERY, (
            Node("query_bind", Type.PERMANENT, value=2), Node("literal", Type.BOOL, value=True)
        ), "BATTLEFIELD"),))
        predicate = Node("gt", Type.BOOL, (third, Node("literal", Type.INT, value=0)))
        self.reject(change(replace(p, locals=3), (0, 1, 0, 1, 0, 0, 1),
                           lambda _: predicate), "query depth")
        p = make([effect(1)])
        choice = Node("choice", Type.UNIT, (Node("controller", Type.PLAYER),
                      Node("literal", Type.INT, value=1)), "discard")
        self.reject(change(p, (0, 1), lambda _: choice), "suspension must be")

    def test_context_and_malformed_tree_fail_closed(self):
        p = make([effect(1)])
        self.reject(change(p, (0, 0), lambda _: Node("target", Type.PLAYER)), "context target")
        self.reject(change(p, (0, 0), lambda n: replace(n, type=Type.INT)), "context controller")
        self.reject(replace(p, body=Node("let", Type.UNIT, (Node("literal", Type.INT, value=1),), 0)),
                    "sequence")
        self.reject(replace(p, target=[]), "target or event binding")


if __name__ == "__main__":
    unittest.main()
