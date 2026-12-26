"""C15 cumulative identity, choice-branch and special-probe tests."""
from collections import defaultdict
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from catalog_choice_recipes import supports_entity_choices
from catalog_fixed_witnesses import install, special_targets
from test_catalog_input import ENUMS, make_rules

BATCH = Path(__file__).parent / "catalog_batches"
FILES = [BATCH / f"core_lab_{index:02}.json" for index in (1, 2, 3)]
CASES = [BATCH / f"core_lab_{index:02}_cases.json" for index in (1, 2, 3)]


class CoreLab03Tests(unittest.TestCase):
    def test_batch_and_all_choices(self):
        enums = SimpleNamespace(**vars(ENUMS))
        enums.CardSubtype = Enum("CardSubtype", "HUMAN CLERIC BIRD SCOUT THOPTER SOLDIER "
                                "MERFOLK WIZARD DRAKE ROGUE BEAST SPIRIT NIGHTMARE "
                                "GOBLIN SHAMAN WARRIOR ELF DRUID PLANT SKELETON HORSE ELEMENTAL WALL RAT")
        cards = loader.load_cards(FILES, make_rules(), enums)
        self.assertEqual(len(cards), 124)
        self.assertEqual(sum(c.kind.name == "CREATURE" for c in cards[44:]), 40)
        self.assertEqual(cards[43].id, "core_lab_layered_logbook")
        self.assertEqual(cards[44].id, "core_lab_ivory_tessellator")
        new = cards[44:]
        dynamic = [c for c in new if "{X}" in c.mana or getattr(c, "modes", ())]
        self.assertEqual(len(dynamic), 14)
        self.assertTrue(all(supports_entity_choices(c) for c in dynamic))
        identities = [{"id": c.id, "native_id": 114 + i} for i, c in enumerate(cards)]
        cpp, report = generate_cases(CASES, identities, [c.id for c in cards], require_coverage=True)
        self.assertEqual(len(report["cases"]), 144)
        self.assertEqual(len(report["exercised_overlay_ids"]), 124)
        self.assertFalse(report["unexercised_overlay_ids"])

        observed = defaultdict(set)
        for case in json.loads(CASES[-1].read_text(encoding="utf-8"))["cases"]:
            for action in case["actions"]:
                if action["kind"] == "cast":
                    key = case["cards"][action["source"]]["id"]
                    observed[key].add((action.get("mode", 0), action.get("x", 0)))
        for card in dynamic:
            modes = getattr(card, "modes", ())
            actual = observed[card.id]
            if modes:
                self.assertEqual(actual, {(mode, 0) for mode in range(1, len(modes) + 1)})
            else:
                self.assertIn((0, 0), actual)
                self.assertTrue(any(x > 0 for _, x in actual))
        self.assertIn("cards::cast_key(3,", cpp)
        self.assertIn("root.mana[static_cast<int>(Color::blue)][1] = 16;", cpp)
        self.assertEqual(sum(bool(special_targets(c)) for c in new), 8)


class WitnessRoutingTests(unittest.TestCase):
    def test_only_selected_authored_targets_use_custom_witnesses(self):
        Zone = Enum("ZoneType", "HAND BATTLEFIELD GRAVEYARD")
        CardType = Enum("CardType", "ARTIFACT ENCHANTMENT")
        Phase = Enum("TurnPhase", "PRECOMBAT_MAIN")
        added, originals = [], []
        player = SimpleNamespace(idx=0, mana_pool=SimpleNamespace(add=lambda values: None))
        state = SimpleNamespace()
        def add(st, name, zone, owner=0):
            added.append((name, zone, owner))
            return name
        def original(name, zone, **kwargs):
            originals.append((name, zone))
            return "original"
        gen = SimpleNamespace(probe=original, fixture=lambda phase: (state, player), add=add,
                              CATALOG={"Artifact witness": SimpleNamespace(types={CardType.ARTIFACT})},
                              COLORS=("blue",), PriorityDecisionRequest=lambda st,p: (st,p),
                              AbilityAction=object)
        entity = SimpleNamespace(probe=original)
        rules = [SimpleNamespace(name=name, program=SimpleNamespace(target=SimpleNamespace(name=target)),
                                 activations=()) for name, target in
                 (("artifact authored", "ARTIFACT"), ("grave authored", "GRAVEYARD_CARD"),
                  ("counter authored", "SPELL"))]
        enums = SimpleNamespace(ZoneType=Zone, CardType=CardType, TurnPhase=Phase)
        def position(name, moves, observe):
            self.assertEqual(name, "answered_shock")
            observe(SimpleNamespace(state=state, player=player), ())
        gen.python_position = position
        with patch.dict(sys.modules, {"game.enums": enums}), patch(
                "catalog_fixed_witnesses.collect", return_value="custom"):
            install(gen, entity, rules)
            self.assertEqual(gen.probe("ordinary", Zone.HAND), "original")
            self.assertEqual(entity.probe("artifact authored", Zone.BATTLEFIELD), "original")
            self.assertEqual(gen.probe("artifact authored", Zone.HAND), "custom")
            self.assertIn(("Artifact witness", Zone.BATTLEFIELD, 0), added)
            self.assertEqual(entity.probe("grave authored", Zone.HAND), "custom")
            self.assertIn(("Nest Robber", Zone.GRAVEYARD, 0), added)
            self.assertEqual(gen.probe("counter authored", Zone.HAND), "custom")
            self.assertIn(("counter authored", Zone.HAND, 0), added)
        self.assertEqual(len(originals), 2)


if __name__ == "__main__":
    unittest.main()
