import struct
import tempfile
from pathlib import Path
import unittest

from run_catalog_capacity_probe import width_contract, write_model, padding_count, previous_coverage


class CapacityProbeTests(unittest.TestCase):
    def test_width_contract_and_model_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "model").mkdir()
            (root / "generated").mkdir()
            (root / "model/encoder.hpp").write_text("constexpr int entity_group_count = 12;")
            (root / "model/entity_encoder.cpp").write_text("constexpr int action_width = 36;")
            (root / "generated/entity_catalog.inc").write_text(
                "constexpr int entity_semantic_width = 336;\n"
                "constexpr EntityWidths entity_widths[] = {{}, {42, 122, 8, 11}, "
                "{72, 139, 20, 11}, {72, 139, 305, 296}};")
            contract = width_contract(root, root / "generated")
            self.assertEqual(contract, (72, 139, 305, 296, 336, 12, 36))
            semantic_path, identity_path = root / "semantic.bin", root / "identity.bin"
            write_model(semantic_path, contract, 6)
            write_model(identity_path, contract, 134)
            semantic = semantic_path.read_bytes()
            identity = identity_path.read_bytes()
            self.assertEqual(semantic[:8], b"CARDPV07")
            self.assertEqual(struct.unpack("<II", semantic[8:16]), (1, 6))
            self.assertEqual(struct.unpack("<II", identity[8:16]), (1, 134))
            self.assertEqual(semantic[16:], identity[16:])
            self.assertEqual(len(semantic), 9848)
            patterned = root / "patterned.bin"
            write_model(patterned, contract, 6, nonzero=True)
            data = patterned.read_bytes()
            self.assertEqual(data[:16], semantic[:16])
            self.assertEqual(len(data), len(semantic))
            self.assertTrue(any(struct.unpack("<" + "d" * ((len(data)-16)//8), data[16:])))
            write_model(patterned, contract, 6, nonzero=True)
            self.assertEqual(patterned.read_bytes(), data)

    def test_padding_and_previous_case_coverage(self):
        self.assertEqual(padding_count(237, 336), 100)
        self.assertEqual(padding_count(335, 336), 2)
        for count in (0, 336, 337):
            with self.assertRaises(ValueError):
                padding_count(count, 336)
        before = [{"id": name} for name in ("base", "a", "b")]
        result = previous_coverage(before, {"base_count": 1}, {"semantic_cases": {
            "exercised_overlay_ids": ["a", "padding"]}})
        self.assertEqual(result, {"required": 2, "covered": 1, "missing": ["b"]})


if __name__ == "__main__":
    unittest.main()
