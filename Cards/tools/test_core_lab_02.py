"""Larger fixed-policy batch and stricter permanent observations."""
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

import catalog_input as loader
from catalog_runtime_cases import generate_cases
from test_catalog_input import ENUMS, make_rules

BATCH = Path(__file__).parent / "catalog_batches"
FILES = [BATCH / f"core_lab_{index:02}.json" for index in (1, 2)]
CASES = [BATCH / f"core_lab_{index:02}_cases.json" for index in (1, 2)]


class CoreLab02Tests(unittest.TestCase):
    def test_batch_and_cumulative_coverage(self):
        enums = SimpleNamespace(**vars(ENUMS))
        enums.CardSubtype = Enum("CardSubtype", "HUMAN CLERIC BIRD SCOUT THOPTER SOLDIER "
                                "MERFOLK WIZARD DRAKE ROGUE BEAST SPIRIT NIGHTMARE "
                                "GOBLIN SHAMAN WARRIOR ELF DRUID PLANT")
        cards = loader.load_cards(FILES, make_rules(), enums)
        self.assertEqual(len(cards), 44)
        self.assertEqual(sum(c.kind.name == "CREATURE" for c in cards[8:]), 20)
        self.assertEqual(cards[7].id, "core_lab_echo_toughness")
        self.assertEqual(cards[8].id, "core_lab_dawn_lattice")
        identities = [{"id": c.id, "native_id": 114 + i} for i, c in enumerate(cards)]
        cpp, report = generate_cases(CASES, identities, [c.id for c in cards],
                                     require_coverage=True)
        self.assertEqual(len(report["cases"]), 43)
        self.assertEqual(len(report["exercised_overlay_ids"]), 44)
        self.assertFalse(report["unexercised_overlay_ids"])
        self.assertIn("stats_0.keywords == (cards::defender | cards::reach)", cpp)
        self.assertIn("stats_0.types == (creature_type | artifact_type)", cpp)
        self.assertIn("stats_0.damage == 4", cpp)
        self.assertIn("end.life[0] == 29", cpp)

    def test_reject_invalid_observations(self):
        document = json.loads(CASES[1].read_text(encoding="utf-8"))
        case = document["cases"][0]
        case["expect"]["stats"][0]["artifact"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            ids = [{"id": case["cards"][0]["id"], "native_id": 122}]
            for field, value in (("keywords", ["bad);"]), ("keywords", ["reach", "reach"]),
                                 ("artifact", 1), ("damage", -1), ("damage", True)):
                with self.subTest(field=field, value=value):
                    edited = json.loads(json.dumps(case))
                    edited["expect"]["stats"][0][field] = value
                    path.write_text(json.dumps({"schema_version": 1, "cases": [edited]}),
                                    encoding="utf-8")
                    with self.assertRaises(ValueError):
                        generate_cases([path], ids, [ids[0]["id"]])


if __name__ == "__main__":
    unittest.main()
