import struct
import tempfile
from pathlib import Path
import unittest

from run_catalog_capacity_probe import width_contract, write_model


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


if __name__ == "__main__":
    unittest.main()
