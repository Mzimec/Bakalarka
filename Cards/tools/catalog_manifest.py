"""Create and verify ordered, append-only authored catalog manifests.

Paths are relative to the Cards root; hashes normalize UTF-8 BOM/newlines.
Manifest creation never modifies live generated files or installs definitions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
from hashlib import sha256

from build_catalogs import names, shared_ids, reserved_native_ids, read_catalogs, audit
from catalog_input import CARD_ID, SCHEMA_VERSION, reject_duplicate_keys


def normalized_text(path):
    return Path(path).read_text(encoding="utf-8-sig")


def text_sha256(path):
    return sha256(normalized_text(path).encode("utf-8")).hexdigest()


def json_file(path):
    return json.loads(normalized_text(path), object_pairs_hook=reject_duplicate_keys)


def identity_rows(native, catalogs):
    audit(catalogs, catalogs)
    base_ids, _ = reserved_native_ids(native, catalogs)
    # The current ABI is one-based and contiguous. A future explicit enum
    # jump must not be silently interpreted as an index in the name array.
    header = (native / "api/priority.hpp").read_text(encoding="utf-8")
    match = re.search(r"enum class CardKind[^\n]*\{(.*?)#define CARDS_SHARED_CARD", header, re.S)
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", match.group(1), flags=re.S)
    for index, item in enumerate((v.strip() for v in body.split(",") if v.strip()), 1):
        explicit = item.partition("=")[2].strip()
        if explicit and int(explicit) != index:
            raise ValueError("noncontiguous native CardKind identity")
    ids = base_ids[:-1] + shared_ids(catalogs["rule_card_order.inc"])
    labels = names(catalogs["encoder_catalog.inc"])
    if len(ids) != len(labels) or len(set(ids)) != len(ids):
        raise ValueError("invalid native identity order")
    return [{"id": key, "name": label, "native_id": i}
            for i, (key, label) in enumerate(zip(ids, labels), 1)]


def identity_sha256(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def resolve_batch(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("batch path must be relative POSIX path")
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != name:
        raise ValueError("batch path must be canonical and inside Cards root")
    path = (root / Path(*pure.parts)).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"batch is missing or outside Cards root: {name}")
    return path


def batch_rows(path, first_id):
    data = json_file(path)
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or not 1 <= data["schema_version"] <= SCHEMA_VERSION
            or not isinstance(data.get("cards"), list) or not data["cards"]):
        raise ValueError(f"invalid or empty definition batch: {path}")
    rows = []
    for index, card in enumerate(data["cards"]):
        if not isinstance(card, dict):
            raise ValueError(f"invalid card identity at {path}:{index}")
        key, label = card.get("id"), card.get("name")
        if (not isinstance(key, str) or not CARD_ID.fullmatch(key) or key == "count"
                or not isinstance(label, str) or not label.strip()):
            raise ValueError(f"invalid card identity at {path}:{index}")
        rows.append({"id": key, "name": label, "native_id": first_id + index})
    return rows


def verify_manifest(data, root, live):
    """Return resolved ordered inputs and expected identities, or fail closed."""
    root = root.resolve()
    if (not isinstance(data, dict) or set(data) != {"manifest_version", "base_count",
            "base_identity_sha256", "batches"} or type(data["manifest_version"]) is not int
            or data["manifest_version"] != 1 or type(data["base_count"]) is not int
            or not 0 < data["base_count"] <= len(live)
            or not isinstance(data["batches"], list)):
        raise ValueError("invalid catalog manifest")
    base = live[:data["base_count"]]
    if identity_sha256(base) != data["base_identity_sha256"]:
        raise ValueError("manifest base identity mismatch")
    expected = list(base)
    keys = {row["id"] for row in expected}
    labels = {row["name"].casefold() for row in expected}
    paths, seen_paths = [], set()
    for batch in data["batches"]:
        if not isinstance(batch, dict) or set(batch) != {"path", "normalized_sha256", "cards"}:
            raise ValueError("invalid manifest batch entry")
        path = resolve_batch(root, batch["path"])
        if path in seen_paths:
            raise ValueError("duplicate batch path in manifest")
        seen_paths.add(path)
        if text_sha256(path) != batch["normalized_sha256"]:
            raise ValueError(f"manifest batch content changed: {batch['path']}")
        rows = batch_rows(path, len(expected) + 1)
        locked = batch["cards"]
        if (not isinstance(locked, list) or any(
                not isinstance(row, dict) or set(row) != {"id", "name", "native_id"}
                or type(row["native_id"]) is not int for row in locked)
                or rows != locked):
            raise ValueError(f"manifest card identities changed: {batch['path']}")
        for row in rows:
            key, label = row["id"], row["name"].casefold()
            if key in keys or label in labels:
                raise ValueError(f"duplicate/reserved card identity: {row['id']} / {row['name']}")
            keys.add(key)
            labels.add(label)
        expected.extend(rows)
        paths.append(path)
    if len(live) > len(expected) or live != expected[:len(live)]:
        raise ValueError("live catalog is not a prefix of manifest identity order")
    # Any committed live subset must correspond to complete batches.
    boundaries = {len(base)}
    count = len(base)
    for batch in data["batches"]:
        count += len(batch["cards"])
        boundaries.add(count)
    if len(live) not in boundaries:
        raise ValueError("live catalog ends inside an authored batch")
    return paths, expected


def load_manifest(path, native, catalogs):
    data = json_file(path)
    return verify_manifest(data, native.parent, identity_rows(native, catalogs))


def extend_manifest(root, live, definitions, previous=None):
    if previous is None:
        previous = {"manifest_version": 1, "base_count": len(live),
                    "base_identity_sha256": identity_sha256(live), "batches": []}
    _, expected = verify_manifest(previous, root, live)
    result = dict(previous, batches=list(previous["batches"]))
    count = len(expected)
    root = root.resolve()
    for path in definitions:
        path = Path(path).resolve()
        if root not in path.parents:
            raise ValueError(f"batch outside Cards root: {path}")
        name = path.relative_to(root).as_posix()
        resolve_batch(root, name)
        rows = batch_rows(path, count + 1)
        result["batches"].append({"path": name, "normalized_sha256": text_sha256(path), "cards": rows})
        count += len(rows)
    verify_manifest(result, root, live)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--definitions", type=Path, action="append", default=[])
    parser.add_argument("--previous", type=Path, help="Extend an existing manifest without changing previous batches")
    args = parser.parse_args()
    native, output = args.native_root.resolve(), args.output.resolve()
    if output.exists() or output == native or native in output.parents:
        parser.error("output must be fresh and outside the native source tree")
    if not args.definitions:
        parser.error("at least one new batch is required")
    output.mkdir(parents=True)
    report = {"status": "failed", "native_build": "not_run", "runtime_semantics": "not_validated"}
    try:
        live = identity_rows(native, read_catalogs(native / "generated"))
        previous = json_file(args.previous) if args.previous else None
        data = extend_manifest(native.parent, live, args.definitions, previous)
        target = output / "manifest.json"
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _, expected = verify_manifest(data, native.parent, live)
        report.update(status="passed", manifest=str(target), manifest_sha256=text_sha256(target),
                      base_count=data["base_count"], live_count=len(live),
                      expected_count=len(expected), batch_count=len(data["batches"]),
                      appended=expected[len(live):])
    except (OSError, ValueError) as error:
        report["error"] = str(error)
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        print(output / "summary.json")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
