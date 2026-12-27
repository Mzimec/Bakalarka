import json
from pathlib import Path
import tempfile
import unittest

from catalog_set_index import build_index, load_set, select_pool


def card(key, name, **payload):
    return {"id": key, "name": name, "kind": "CREATURE", "mana": "{1}",
            "power": 1, "toughness": 2, **payload}


def live(key, name, number):
    return {"id": key, "name": name, "native_id": number}


class SetIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.live = [live("base_unit", "Base Unit", 1), live("other_unit", "Other Unit", 2)]

    def source(self, code, rows, version=9, reorder_keys=False):
        path = self.root / (code + ".json")
        path.write_text(json.dumps({"schema_version": version, "cards": rows},
                                   sort_keys=reorder_keys), encoding="utf-8")
        return load_set(code, path)

    def test_exact_reprint_dedup_and_order(self):
        row = card("base_unit", "Base Unit")
        a = self.source("a", [row, card("other_unit", "Other Unit")])
        b = self.source("b", [row], reorder_keys=True)
        index = build_index(self.live, [a, b])
        self.assertEqual(index["counts"]["records"], 3)
        self.assertEqual(index["counts"]["identity_groups"], 2)
        self.assertEqual(index["counts"]["exact_cross_set_reprints"], 1)
        self.assertEqual(select_pool(index, ["a", "b"])["native_ids"], [1, 2])
        self.assertEqual(select_pool(index, ["b"])["native_ids"], [1])
        self.assertEqual(select_pool(index, ["a"])["native_ids"], [1, 2])
        self.assertEqual(index, build_index(self.live, [b, a]))

    def test_uninstalled_reprint_has_no_native_id(self):
        row = card("new_unit", "New Unit")
        a = self.source("a", [row])
        b = self.source("b", [row])
        index = build_index(self.live, [a, b])
        self.assertEqual(index["counts"]["exact_cross_set_reprints"], 1)
        self.assertEqual(index["entries"][0]["status"], "uninstalled")
        result = select_pool(index, ["a", "b"])
        self.assertEqual(result["native_ids"], [])
        self.assertFalse(result["complete"])
        self.assertEqual(result["unresolved_count"], 1)

    def test_differing_drafts_require_review(self):
        a = self.source("a", [card("new_unit", "New Unit", power=1)])
        b = self.source("b", [card("new_unit", "New Unit", power=2)])
        index = build_index(self.live, [a, b])
        self.assertEqual(index["counts"]["exact_cross_set_reprints"], 0)
        self.assertEqual(index["entries"][0]["status"], "definition_conflict")
        self.assertEqual(index["entries"][0]["definition_variant_count"], 2)

    def test_installed_is_authoritative_but_draft_difference_visible(self):
        a = self.source("a", [card("base_unit", "Base Unit", power=1)])
        b = self.source("b", [card("base_unit", "Base Unit", power=2)])
        index = build_index(self.live, [a, b])
        pool = select_pool(index, ["a", "b"])
        self.assertEqual(pool["native_ids"], [1])
        self.assertEqual(pool["installed_with_draft_conflicts"], 1)
        self.assertTrue(index["entries"][0]["draft_definition_conflict"])
        self.assertEqual(index["runtime_semantics"], "not_validated")

    def test_name_and_id_collisions_not_silently_merged(self):
        a = self.source("a", [card("base_unit", "Unrelated"), card("new_unit", "Base Unit")])
        index = build_index(self.live, [a])
        self.assertEqual(index["counts"]["identity_groups"], 1)
        row = index["entries"][0]
        self.assertEqual(row["status"], "identity_conflict")
        self.assertIsNone(row["canonical_id"])
        self.assertEqual(select_pool(index, ["a"])["native_ids"], [])

    def test_reviewed_alias_preserves_existing_native_id(self):
        a = self.source("a", [card("legacy_unit", "Base Unit")])
        without = build_index(self.live, [a])
        self.assertEqual(without["entries"][0]["status"], "identity_conflict")
        result = build_index(self.live, [a], {"legacy_unit": "base_unit"})
        self.assertEqual(result["entries"][0]["canonical_id"], "base_unit")
        self.assertEqual(result["entries"][0]["occurrences"][0]["id"], "legacy_unit")
        self.assertEqual(select_pool(result, ["a"])["native_ids"], [1])

    def test_alias_refuses_disagreement_chains_and_native_rewrites(self):
        a = self.source("a", [card("alias1", "Base Unit"), card("alias2", "Base Unit"),
                              card("wrong", "Wrong")])
        for bad in ({"alias1": "alias2", "alias2": "base_unit"},
                    {"wrong": "base_unit"}, {"base_unit": "other_unit"},
                    {"missing": "base_unit"}, {"alias1": "missing"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_index(self.live, [a], bad)

    def test_schema_version_is_part_of_variant(self):
        a = self.source("a", [card("new_unit", "New Unit")], version=8)
        b = self.source("b", [card("new_unit", "New Unit")], version=9)
        self.assertEqual(build_index(self.live, [a, b])["entries"][0]["status"],
                         "definition_conflict")

    def test_auxiliary_records_never_in_deck_pool(self):
        a = self.source("a", [card("base_unit", "Base Unit"),
                              card("token_unit", "Token Unit", token=True),
                              card("LEGACY_TOKEN", "Legacy Token"),
                              card("emblem_unit", "Marker", kind="EMBLEM")])
        index = build_index(self.live, [a])
        self.assertEqual(index["counts"]["records"], 4)
        self.assertEqual(index["counts"]["auxiliary_records"], 3)
        self.assertEqual(index["counts"]["identity_review_records"], 1)
        pool = select_pool(index, ["a"])
        self.assertEqual(pool["native_ids"], [1])
        self.assertEqual(pool["identity_review_count"], 1)
        self.assertFalse(pool["complete"])

    def test_same_set_duplicate_is_not_a_cross_set_reprint(self):
        row = card("base_unit", "Base Unit")
        index = build_index(self.live, [self.source("a", [row, row])])
        self.assertEqual(index["counts"]["same_set_duplicate_rows"], 1)
        self.assertEqual(index["counts"]["exact_cross_set_reprints"], 0)
        self.assertEqual(select_pool(index, ["a"])["native_ids"], [1])

    def test_invalid_selection_and_native_order(self):
        a = self.source("a", [card("base_unit", "Base Unit")])
        index = build_index(self.live, [a])
        for codes in ([], ["z"], ["a", "a"]):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                select_pool(index, codes)
        with self.assertRaises(ValueError):
            build_index([live("base_unit", "Base Unit", 2)], [a])
        with self.assertRaises(ValueError):
            build_index(self.live, [a, a])

    def test_malformed_file_rejected(self):
        path = self.root / "bad.json"
        path.write_text('{"schema_version":9,"cards":[}')
        with self.assertRaises(ValueError):
            load_set("bad", path)
        path.write_text('{"schema_version":9,"cards":[{"id":"a","id":"b","name":"A"}]}')
        with self.assertRaises(ValueError):
            load_set("bad", path)


if __name__ == "__main__":
    unittest.main()
