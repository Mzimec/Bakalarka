"""One fixed player command, shared across program roles and bindings."""
import json
from pathlib import Path
import tempfile
import unittest

from catalog_compiler import ir
from catalog_compiler.neural_tables import NeuralCompiler, kind
from catalog_compiler.program_projection import command_node, consumes_target
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card
from stage_native_catalog import compile_catalog

NATIVE=Path(__file__).resolve().parents[1]/"native"
FIXTURE=NATIVE.parent/"tools/catalog_compiler/probe/player_primitives.json"


def spell(commands,target=None):
    program={"commands":commands}
    if target:program["target"]=target
    return dict(id="c44_test",name="C44 Test",kind="INSTANT",mana="{B}",program=program)


def decode(row):
    return decode_card(row,"test",ir,native_enums(NATIVE),version=9)


class PlayerCommandTests(unittest.TestCase):
    def test_explicit_and_implicit_bindings(self):
        card=decode(spell([{"op":"DRAW","recipient":"CONTROLLER","amount":1},
                           {"op":"MILL","recipient":"TARGET_PLAYER","amount":2},
                           {"op":"LOSE_LIFE","recipient":"OPPONENTS","amount":1}],"PLAYER"))
        a,b,c=card.program.commands
        self.assertIs(a.player,ir.PlayerRecipient.CONTROLLER)
        self.assertIs(b.player,ir.PlayerRecipient.BOUND_PLAYER)
        self.assertIs(c.player,ir.PlayerRecipient.OPPONENT)
        self.assertEqual([consumes_target(x,card.program.target) for x in (a,b,c)],[False,True,False])
        self.assertEqual(dict(command_node(a,card.program.target).attributes)["recipient"],"controller")
        self.assertEqual(dict(command_node(b,card.program.target).attributes)["recipient"],"target")
        self.assertEqual(command_node(c,card.program.target).kind,"unknown")
        self.assertEqual(dict(command_node(c,card.program.target).attributes)["recipient"],"unspecified")
        implicit=decode(spell([{"op":"DRAW","amount":1}],"PLAYER"))
        self.assertTrue(consumes_target(implicit.program.commands[0],implicit.program.target))
        self.assertIs(implicit.program.commands[0].player,None)

    def test_ambiguity_fails_closed(self):
        for row in (
            spell([{"op":"MILL","recipient":"TARGET_PLAYER","amount":1}]),
            spell([{"op":"DRAW","recipient":"GIFT_RECIPIENT","amount":1}]),
            spell([{"op":"LOSE_LIFE","recipient":"EVENT_PLAYER","amount":1}]),
            spell([{"op":"GAIN_LIFE","recipient":"OPPONENT","amount":1}],"PLAYER"),
            spell([{"op":"LOSE_LIFE","amount":1}],"PLAYER"),
            spell([{"op":"DRAW","recipient":"CONTROLLER","amount":1}],"PLAYER"),
            spell([{"op":"CREATE_TOKENS","token":"GOBLIN","amount":1}],"CREATURE"),
            spell([{"op":"LOSE_LIFE","recipient":"TARGET_PLAYER","amount":1}],"CREATURE"),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                decode(row)
        row=spell([{"op":"DRAW","amount":1}],"OPPONENT")
        row["program"]["target_relation"]="OWN"
        with self.assertRaises(ValueError):decode(row)

    def test_combined_fixture_catalog(self):
        generated,report=compile_catalog(NATIVE,[FIXTURE])
        self.assertTrue(report["model_dimensions_unchanged"])
        rules=generated["rule_definitions.inc"]
        for code in ("PlayerSelector::controller","PlayerSelector::opponent","PlayerSelector::bound_player",
                     "PlayerSelector::both","PlayerSelector::active_player","Op::lose_life","Op::mill"):
            self.assertIn(code,rules)
        comp=NeuralCompiler(generated)
        idx=report["appended"][0]["native_id"]
        # The target-consuming mill and life loss must have their own binding;
        # the controller draw does not inherit the opponent target.
        stack=comp.pool.decode(comp.base["spell_v4"][idx][4])
        self.assertIn("draw",[kind(r) for r in stack])
        self.assertIn("unknown",[kind(r) for r in stack])
        self.assertIn("move_zone",[kind(r) for r in stack])

    def test_aliases_and_targeted_token_adjunct(self):
        row=json.loads(FIXTURE.read_text())["cards"][0]
        card=decode(row)
        self.assertIs(card.program.target,ir.Target.PLAYER)
        self.assertIs(card.program.target_relation,ir.RecipientController.OPPOSING)
        self.assertIs(card.program.commands[4].player,ir.PlayerRecipient.BOTH)
        side=decode(json.loads(FIXTURE.read_text())["cards"][3])
        self.assertEqual([consumes_target(c,side.program.target) for c in side.program.commands],[True,False])


if __name__=="__main__":
    unittest.main()
