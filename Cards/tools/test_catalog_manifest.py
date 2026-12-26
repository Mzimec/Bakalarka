from pathlib import Path
import json
import tempfile
import unittest

from catalog_manifest import (extend_manifest, verify_manifest, text_sha256,
                              identity_rows, resolve_batch)
from test_build_catalogs import make_catalogs


def row(key, label, index):
    return {"id": key, "name": label, "native_id": index}


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = [row("base", "Base", 1)]
        self.first = self.write_batch("a.json", [("a", "Alpha"), ("b", "Beta")])
        self.second = self.write_batch("b.json", [("c", "Gamma")])

    def write_batch(self, path, identities):
        path = self.root / path
        path.write_text(json.dumps({"schema_version": 1,
                                    "cards": [{"id": key, "name": label} for key, label in identities]}),
                        encoding="utf-8")
        return path

    def test_append_and_installed_prefix(self):
        first = extend_manifest(self.root, self.base, [self.first])
        second = extend_manifest(self.root, self.base, [self.second], first)
        self.assertEqual(second["batches"][:1], first["batches"])
        paths, ids = verify_manifest(second, self.root, self.base)
        self.assertEqual(paths, [self.first, self.second])
        self.assertEqual(ids, self.base + [row("a", "Alpha", 2), row("b", "Beta", 3), row("c", "Gamma", 4)])
        verify_manifest(second, self.root, ids[:3])
        verify_manifest(second, self.root, ids)
        with self.assertRaisesRegex(ValueError, "inside an authored batch"):
            verify_manifest(second, self.root, ids[:2])
        with self.assertRaisesRegex(ValueError, "not a prefix"):
            verify_manifest(second, self.root, ids + [row("d", "Delta", 5)])

    def test_content_lock(self):
        data = extend_manifest(self.root, self.base, [self.first])
        source = self.first.read_text()
        self.first.write_bytes(b"\xef\xbb\xbf" + source.replace(",", ",\n").encode())
        with self.assertRaisesRegex(ValueError, "content changed"):
            verify_manifest(data, self.root, self.base)

    def test_line_ending_portable(self):
        source = self.first.read_text() + "\n"
        self.first.write_bytes(source.encode())
        hash1 = text_sha256(self.first)
        self.first.write_bytes(b"\xef\xbb\xbf" + source.replace("\n", "\r\n").encode())
        self.assertEqual(text_sha256(self.first), hash1)

    def test_duplicate_identity_and_path(self):
        data = extend_manifest(self.root, self.base, [self.first])
        with self.assertRaisesRegex(ValueError, "duplicate batch"):
            extend_manifest(self.root, self.base, [self.first], data)
        duplicate = self.write_batch("duplicate.json", [("c", "ALPHA")])
        with self.assertRaisesRegex(ValueError, "duplicate/reserved"):
            extend_manifest(self.root, self.base, [duplicate], data)
        reserved = self.write_batch("reserved.json", [("base", "New")])
        with self.assertRaisesRegex(ValueError, "duplicate/reserved"):
            extend_manifest(self.root, self.base, [reserved])

    def test_wrong_base_or_ids(self):
        data = extend_manifest(self.root, self.base, [self.first])
        with self.assertRaisesRegex(ValueError, "base identity mismatch"):
            verify_manifest(data, self.root, [row("base2", "Base", 1)])
        data["batches"][0]["cards"][0]["native_id"] = 99
        with self.assertRaisesRegex(ValueError, "card identities changed"):
            verify_manifest(data, self.root, self.base)

    def test_paths(self):
        for name in ("../a.json", "/a.json", "C:/a.json", "foo\\bar", "./a.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_batch(self.root, name)

    def test_identity_rows(self):
        catalogs = make_catalogs((("sample_two", "Sample Two"),))
        native = self.root / "native"
        (native / "api").mkdir(parents=True)
        (native / "api/priority.hpp").write_text("enum class CardKind : int {\n"
                                                 "sample_one = 1,\n#define CARDS_SHARED_CARD(name) name,\n};")
        self.assertEqual(identity_rows(native, catalogs),
                         [row("sample_one", "Sample One", 1), row("sample_two", "Sample Two", 2)])


if __name__ == "__main__":
    unittest.main()
