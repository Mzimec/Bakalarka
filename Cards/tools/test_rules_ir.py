"""R1 unit tests: strict source validation, graph invariants, lowering, migration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.vocabulary import CardType
from compile_rules_ir import compile_module
from rules_ir import decode_module, compile_program, semantic_graph
from rules_ir.semantic import DecodeError
from rules_ir.legacy_adapter import Translator, Unsupported, audit

NATIVE = Path(__file__).resolve().parents[1]/"native"
FIXTURE = Path(__file__).resolve().parent/"rules_ir"/"fixtures"/"abilities.json"

def module(rows):
    return {"schema_version":10,"abilities":[{"id":"probe","program":rows}]}

def ref(n):
    return {"ref":n}

def do(amount, player=None):
    return {"do":"gain_life", "player":player if player is not None else ref("controller"), "amount":amount}

def expr(op,*args):
    return {"op":op,"args":list(args)}

def count(zone="BATTLEFIELD", where=True):
    return {"op":"count","select":{"zone":zone,"bind":"item","where":where}}

def program(rows):
    return decode_module(module(rows), subtypes=["CAT"])[0]


class SemanticTests(unittest.TestCase):
    def assert_reject(self, rows, text):
        with self.assertRaisesRegex(DecodeError, text):
            program(rows)

    def test_strict_shapes_and_types(self):
        for rows, reason in [
            ([do(True)],"expected int"), ([do(2, 0)],"expected player"),
            ([do(expr("add",1,True))],"add expects"), ([do({"op":"magic","args":[]})],"unsupported expression"),
            ([{"do":"draw","amount":1,"player":ref("controller"),"typo":1}],"unsupported"),
            ([do(1000001)],"out of range"), ([do(expr("if",True,1,False))],"equal branch types"),
            ([do(expr("eq",1,True))],"equality requires"), ([do(count("HAND"))],"unsupported query zone"),
            ([do(count(where=1))],"expected bool"), ([do(expr("power",ref("source")))],"power expects"),
        ]:
            with self.subTest(rows=rows): self.assert_reject(rows, reason)

    def test_query_permanent_vs_nonpermanent_types(self):
        self.assert_reject([do(count("GRAVEYARD",expr("gt",expr("power",ref("item")),0)))],"power expects")
        self.assert_reject([do(count(where={"op":"has_subtype","object":ref("item"),"subtype":"FAKE"}))],"unknown subtype")
        self.assertEqual(program([do(count(where=expr("ne",ref("item"),ref("source"))))]).locals,1)

    def test_lexical_scope(self):
        self.assert_reject([do(ref("later")),{"let":"later","value":2}],"unbound")
        self.assert_reject([{"let":"x","value":2},{"let":"x","value":3}],"already in scope")
        self.assert_reject([{"let":"controller","value":2}],"reserved")
        self.assert_reject([{"if":True,"then":[{"let":"x","value":2}]},do(ref("x"))],"unbound")
        self.assert_reject([do(count()),do(expr("mana_value",ref("item")))],"unbound")
        self.assert_reject([{"let":"x","value":ref("x")}],"unbound")
        # Sibling branches can reuse source names; resolved slots are distinct.
        p = program([{"if":True,"then":[{"let":"x","value":1}],"else":[{"let":"x","value":2}]}])
        self.assertEqual(p.locals,2)

    def test_nested_selector_limits(self):
        nested = count(where=expr("gt", {"op":"count","select":{"zone":"GRAVEYARD","bind":"inner","where":True}},0))
        c = compile_program(program([do(nested)]))
        self.assertEqual(len(c.queries),2)
        self.assertTrue(all(q.predicate>0 for q in c.queries))
        too_deep = count(where=expr("gt",{"op":"count","select":{"zone":"GRAVEYARD","bind":"inner","where":
            expr("gt",{"op":"count","select":{"zone":"EXILE","bind":"third","where":True}},0)}},0))
        self.assert_reject([do(too_deep)],"query depth")

    def test_graph_alpha_renaming_and_binding_edges(self):
        a = program([{"let":"one","value":count()}, do(ref("one"))])
        b = program([{"let":"renamed","value":count()}, do(ref("renamed"))])
        self.assertEqual(semantic_graph(a), semantic_graph(b))
        self.assertEqual(compile_program(a), compile_program(b))
        graph = semantic_graph(a)
        self.assertTrue(any(e["role"]=="binding" for e in graph["edges"]))
        self.assertNotIn('"unknown"',json.dumps(graph))
        self.assertNotIn('"one"',json.dumps(graph))

    def test_optimization_separate_from_graph(self):
        p = program([do(expr("add",2,expr("mul",3,4)))])
        c = compile_program(p)
        self.assertEqual([(i.op,i.a) for i in c.instructions],
                         [("controller",0),("push",14),("effect","gain_life"),("halt",0)])
        self.assertEqual({n["op"] for n in semantic_graph(p)["nodes"]} & {"add","mul"},{"add","mul"})
        # Integer arithmetic saturates deterministically, bools do not coerce.
        self.assertEqual(compile_program(program([do(expr("mul",1000000,1000000))])).instructions[1].a,1000000)

    def test_flags_and_short_circuit(self):
        p = program([do(expr("if",False,expr("cards_drawn",ref("controller")),1))])
        self.assertFalse(compile_program(p).reads_history)
        p = program([{"do":"draw","player":ref("controller"),"amount":expr("cards_drawn",ref("controller"))}])
        c = compile_program(p)
        self.assertTrue(c.reads_library and c.reads_history)
        p = program([{"if":expr("and",expr("gt",expr("life",ref("controller")),0),expr("exists",ref("source"))),
                      "then":[do(1)]}])
        c = compile_program(p)
        self.assertTrue(any(i.op=="jump_false" for i in c.instructions))
        self.assertTrue(all(i.a>idx for idx,i in enumerate(c.instructions) if i.op.startswith("jump")))

    def test_r1d_checked_bindings_and_batches(self):
        src = module([{"do":"tap", "zone":"BATTLEFIELD", "object":ref("target")},
                    do({"op":"if_live", "object":ref("target"), "zone":"BATTLEFIELD", "bind":"live",
                        "then":expr("power",ref("live")), "else":0})])
        src["abilities"][0]["target"]="object"
        p, = decode_module(src)
        code=compile_program(p)
        self.assertEqual(code.target,"object")
        self.assertTrue(any(i.op=="bind_live" for i in code.instructions))
        self.assertTrue(any(e["role"]=="binding" for e in semantic_graph(p)["edges"]))
        self.assert_reject([{"do":"tap","zone":"BATTLEFIELD","object":ref("target")}],"unbound")
        self.assert_reject([{"do":"tap","zone":"GRAVEYARD","object":ref("source")}],"requires battlefield")
        self.assert_reject([{"do":"create_tokens","player":ref("controller"),"amount":1,"token":"typo"}],"unlinked token")
        self.assert_reject([{"do":"add_counters","select":{"zone":"BATTLEFIELD","bind":"c","where":True},"amount":expr("power",ref("c"))}],"unbound")
        self.assert_reject([do({"op":"if_live","object":ref("source"),"zone":"BATTLEFIELD","bind":"x","then":ref("x"),"else":ref("x")})],"unbound")

    def test_resumable_choice_program(self):
        rows=[{"let":"captured","value":expr("life",ref("controller"))},
              {"do":"scry","player":ref("controller"),"amount":2},
              {"do":"discard","player":ref("controller"),"amount":1},
              do(ref("captured"))]
        p=program(rows); c=compile_program(p)
        self.assertTrue(c.can_suspend and c.reads_library)
        self.assertEqual(c.persistent_locals,1)
        self.assertEqual([i.a for i in c.instructions if i.op=="choice"],["scry","discard"])
        self.assertTrue(any(n["op"]=="choice" for n in semantic_graph(p)["nodes"]))
        self.assert_reject([{"do":"surveil","player":ref("controller"),"amount":5}],"literal count")
        with self.assertRaisesRegex(ValueError,"object local across choice"):
            compile_program(program([{"let":"object","value":ref("source")}, rows[1]]))

    def test_library_selection(self):
        row={"do":"search_library","player":ref("controller"),"selection":{"kinds":["LAND"],"maximum":2,"destination":"HAND"}}
        p=program([row,do(1)]); c=compile_program(p)
        self.assertTrue(c.can_suspend and c.reads_library)
        self.assertEqual(len(c.searches),1)
        self.assertTrue(any(n["op"]=="library_selection" for n in semantic_graph(p)["nodes"]))
        for spec in ({"kinds":["BAD"]},{"destination":"BATTLEFIELD","kinds":["CREATURE"]},
                     {"look_count":2,"remaining_destination":"ABSENT"},{"minimum":3,"maximum":2}):
            self.assert_reject([{**row,"selection":spec}],"selection|remainder")
        self.assertEqual(Translator().command(ir.Command(ir.Op.SEARCH_LIBRARY,search=ir.LibrarySearch()))[0]["do"],"search_library")

    def test_typed_damage_event_and_counter(self):
        def bound(target, rows, event="none"):
            return decode_module({"schema_version":10,"abilities":[{"id":"probe","target":target,"event":event,"program":rows}]})[0]
        damage={"do":"damage","recipient":ref("target"),"amount":3}
        p=bound("damageable",[damage]); c=compile_program(p)
        self.assertTrue(c.reads_source_facts)
        self.assertEqual(next(i.a for i in c.instructions if i.op=="damage"),"damageable")
        with self.assertRaisesRegex(DecodeError,"damage requires"):
            bound("spell",[damage])
        with self.assertRaisesRegex(DecodeError,"expected spell"):
            bound("object",[{"do":"counter_spell","spell":ref("target")}])
        p=bound("spell",[{"do":"counter_spell","spell":ref("target")}])
        self.assertTrue(any(i.op=="counter_spell" for i in compile_program(p).instructions))
        p=bound("none",[{**damage,"recipient":ref("event_subject")}],event="player")
        self.assertEqual(semantic_graph(p)["event_binding"],"player")
        c=compile_program(bound("none",[{**damage,"recipient":ref("event_subject")},{"do":"discard","player":ref("controller"),"amount":1}],event="player"))
        self.assertTrue(c.can_suspend and c.reads_source_facts)
        self.assert_reject([{"do":"damage","recipient":1,"amount":3}],"damage requires")
        p=program([{"do":"damage","select":{"zone":"BATTLEFIELD","bind":"c","where":expr("attacking",ref("c"))},"amount":2}])
        self.assertEqual(len(compile_program(p).queries),1)
        p=program([do(expr("source_power_lki"))])
        self.assertTrue(compile_program(p).reads_source_facts)

    def test_r1g_generic_choice_graph_and_flags(self):
        rows=[{"choose":"decision","player":ref("controller")},
              {"if":ref("decision"),"then":[{"do":"add_counters","object":ref("source"),"zone":"BATTLEFIELD","amount":2}],
               "else":[{"do":"create_tokens","player":ref("controller"),"amount":1,"token":"goblin_token",
                        "attacking":expr("opponent",ref("controller")),"delay":"SACRIFICE"}]},
              {"do":"force_sacrifice","player":expr("opponent",ref("controller")),"amount":1},
              {"do":"tap_skip_untap","object":ref("source"),"zone":"BATTLEFIELD"}]
        p,=decode_module(module(rows),tokens=("goblin_token",))
        c=compile_program(p)
        self.assertTrue(c.can_suspend and c.creates_tokens and c.schedules_delays and c.reads_source_facts and c.skips_untap)
        self.assertEqual(c.binary_locals,1)
        self.assertEqual([i.a for i in c.instructions if i.op=="choice"],["binary","force_sacrifice"])
        g=semantic_graph(p)
        self.assertTrue(any(g["nodes"][edge["to"]]["op"]=="choose_binary" for edge in g["edges"] if edge["role"]=="binding"))
        self.assert_reject([{"do":"return_battlefield","object":ref("source"),"zone":"BATTLEFIELD"}],"entry move")
        self.assert_reject([{"do":"tap","object":{"op":"moved_to","object":ref("source"),"zone":"BATTLEFIELD"},"zone":"BATTLEFIELD"}],"successor zone")
        self.assert_reject([{"choose":"decision","player":1}],"expected player")
        self.assert_reject([{"if":True,"then":[{"choose":"decision","player":ref("controller")}]},{"if":ref("decision"),"then":[]}],"unbound")

    def test_r1h_context_and_fail_closed(self):
        def target_module(rows, target, second="none"):
            d=module(rows)
            d["abilities"][0].update(target=target,second_target=second)
            return decode_module(d)[0]
        self.assert_reject([do(count("TARGETS"))],"target collection")
        q=target_module([do(count("TARGETS"))],"object_range")
        self.assertTrue(compile_program(q).queries[0].zone=="TARGETS")
        self.assert_reject([do(expr("payment_x",1))],"payment_x expects")
        with self.assertRaisesRegex(ValueError,"target collection across choice"):
            compile_program(target_module([{"choose":"accept","player":ref("controller")}],"object_range"))
        with self.assertRaisesRegex(DecodeError,"unsupported second target"):
            target_module([do(1)],"none","object")
        with self.assertRaisesRegex(DecodeError,"power expects"):
            target_module([do(expr("power",ref("target")))],"optional_object")
        l={"do":"apply_layers","duration":"UNTIL_CLEANUP","object":ref("source"),
           "changes":[{"layer":"SET_PT","power":3,"toughness":4,"depends_on":[1]}]}
        self.assert_reject([l],"unknown layer dependency")
        l["changes"][0]["depends_on"]=[]
        c=compile_program(program([l]))
        self.assertTrue(c.modifies_toughness)
        self.assertEqual(len(c.layers),1)
        p=target_module([do(expr("payment_bonus"))],"object","object")
        self.assertTrue(compile_program(p).reads_payment)
        self.assertEqual(semantic_graph(p)["second_target_binding"],"object")

    def test_module_duplicates_and_schema(self):
        d = module([do(1)])
        d["abilities"].append(copy.deepcopy(d["abilities"][0]))
        with self.assertRaisesRegex(DecodeError,"duplicate definition"):
            decode_module(d)
        with self.assertRaisesRegex(DecodeError,"schema 10"):
            decode_module({"schema_version":9,"abilities":[]})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.json"
            p.write_text('{"schema_version":10,"schema_version":10,"abilities":[]}')
            with self.assertRaisesRegex(ValueError,"duplicate JSON field"):
                compile_module(p,NATIVE)

    def test_fixture_compilation_deterministic(self):
        cpp, graph, report = compile_module(FIXTURE,NATIVE)
        self.assertEqual((cpp,graph,report),compile_module(FIXTURE,NATIVE))
        self.assertIn("r1_program_sequence",cpp)
        self.assertEqual(report["ability_count"],33)
        self.assertFalse(report["installable"] or report["model_ready"])
        self.assertTrue(any(n["op"]=="has_subtype" for n in graph["abilities"]["sequence"]["nodes"]))


class MigrationTests(unittest.TestCase):
    def test_named_count_and_live_predicate(self):
        count_q = ir.CountSelector(kinds=(CardType.CREATURE,))
        commands = (
            ir.Command(ir.Op.STORE_SCALAR,result_slot=0,amount_expr=ir.ScalarExpr("count",count=count_q)),
            ir.Command(ir.Op.GAIN_LIFE,amount_expr=ir.ScalarExpr("result",slot=0),
                       condition=ir.Predicate.compare(ir.PredicateField.CONTROLLER_LIFE,ir.Comparison.AT_LEAST,5)),
        )
        rows = Translator().body(ir.Program("spell",commands))
        p = program(rows)
        self.assertEqual(len(compile_program(p).queries),1)
        self.assertTrue(any(e["role"]=="binding" for e in semantic_graph(p)["edges"]))

    def test_both_recipient_evaluates_once(self):
        c = ir.Command(ir.Op.GAIN_LIFE,player=ir.PlayerRecipient.BOTH,
                       amount_expr=ir.ScalarExpr("count",count=ir.CountSelector()))
        rows = Translator().command(c)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[1]["amount"],rows[2]["amount"])
        self.assertEqual(len(compile_program(program(rows)).queries),1)

    def test_required_object_and_player_migration(self):
        translator=Translator()
        rows=translator.body(ir.Program("spell",(ir.Command(ir.Op.EXILE),),target=ir.Target.CREATURE))
        self.assertEqual(translator.binding,"object")
        self.assertEqual(rows,[{"do":"exile","zone":"BATTLEFIELD","object":ref("target")}])
        module_data=module(rows); module_data["abilities"][0]["target"]=translator.binding
        self.assertEqual(compile_program(decode_module(module_data)[0]).target,"object")
        player=Translator()
        rows=player.body(ir.Program("spell",(ir.Command(ir.Op.DRAW,amount=1),),target=ir.Target.PLAYER))
        self.assertEqual(player.binding,"player")
        self.assertEqual(rows[0]["player"],ref("target"))

    def test_group_keyword_and_token_migration(self):
        group=ir.CreatureGroup(controller=ir.RecipientController.OWN,excluded_keywords=("flying",))
        command=ir.Command(ir.Op.MODIFY_GROUP,amount=1,toughness=1,duration=ir.Duration.UNTIL_CLEANUP,
                           group=group,grant_keywords=("flying",))
        p=program(Translator().body(ir.Program("spell",(command,))))
        c=compile_program(p)
        self.assertTrue(c.grants_keywords and c.modifies_toughness)
        self.assertTrue(any(i.op=="has_keyword" for i in c.instructions))
        rows=Translator().body(ir.Program("spell",(ir.Command(ir.Op.CREATE_TOKENS,amount=2,token=ir.TokenKind.GOBLIN),)))
        p,=decode_module(module(rows),tokens=("goblin_token",))
        self.assertTrue(compile_program(p).creates_tokens)
        with self.assertRaisesRegex(DecodeError,"unlinked token"):
            decode_module(module(rows),tokens=("creature_not_token",))

    def test_fail_closed(self):
        for p in (ir.Program("x",(ir.Command(ir.Op.DRAW,amount=1),),target=ir.Target.PLAYER,target_optional=True),
                  ir.Program("x",(ir.Command(ir.Op.CREATE_TOKENS,amount=1),)),
                  ir.Program("x",(ir.Command(ir.Op.GAIN_LIFE,amount=1,adds_x=True),)),
                  ir.Program("x",(ir.Command(ir.Op.GAIN_LIFE,amount_expr=ir.ScalarExpr("unsupported_scalar")),))):
            with self.assertRaises(Unsupported):
                Translator().body(p)


if __name__ == "__main__":
    unittest.main()
