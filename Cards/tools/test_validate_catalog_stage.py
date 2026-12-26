import json
from pathlib import Path
import tempfile
import unittest

from build_catalogs import FILES, digest
from validate_catalog_stage import verify_stage


class StageValidationTests(unittest.TestCase):
    def test_hash_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stage, native = root / "stage", root / "native"
            (stage / "generated").mkdir(parents=True)
            (native / "generated").mkdir(parents=True)
            report = {"status": "passed", "files": {}}
            for name in FILES:
                old, new = f"old {name}\n", f"new {name}\n"
                (native / "generated" / name).write_text(old, encoding="utf-8")
                (stage / "generated" / name).write_text(new, encoding="utf-8")
                report["files"][name] = {
                    "baseline_sha256": digest(old), "generated_sha256": digest(new),
                }
            (stage / "summary.json").write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(verify_stage(stage, native), report)
            (stage / "generated" / FILES[0]).write_text("wrong", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "staged hash mismatch"):
                verify_stage(stage, native)
            (stage / "generated" / FILES[0]).write_text(f"new {FILES[0]}\n", encoding="utf-8")
            (native / "generated" / FILES[0]).write_text("wrong", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "live baseline changed"):
                verify_stage(stage, native)


if __name__ == "__main__":
    unittest.main()
