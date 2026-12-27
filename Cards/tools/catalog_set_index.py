"""Index authored set memberships independently of executable catalog identity.

No definition is installed, rewritten, or granted a native ID. The live catalog
is authoritative for installed identities. Differing draft payloads and
ambiguous identities are surfaced for review, not silently merged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from build_catalogs import read_catalogs
from catalog_input import CARD_ID, SCHEMA_VERSION, reject_duplicate_keys
from catalog_manifest import identity_rows, identity_sha256


SET_ID = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")


def canonical_hash(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def identity(row, where):
    key, label = row.get("id"), row.get("name")
    if (not isinstance(key, str) or not CARD_ID.fullmatch(key) or key == "count"
            or not isinstance(label, str) or not label.strip()):
        raise ValueError(f"{where}: invalid identity")
    return key, label.casefold()


def reject_nonfinite(value):
    raise ValueError(f"non-JSON numeric constant: {value}")


def load_set(code, path):
    if not isinstance(code, str) or not SET_ID.fullmatch(code):
        raise ValueError(f"invalid set code: {code!r}")
    path = Path(path)
    source = path.read_text(encoding="utf-8-sig")
    data = json.loads(source, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_nonfinite)
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or not 1 <= data["schema_version"] <= SCHEMA_VERSION
            or not isinstance(data.get("cards"), list) or not data["cards"]):
        raise ValueError(f"{path}: invalid or empty set input")
    rows, auxiliary = [], []
    for index, row in enumerate(data["cards"]):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: cards[{index}] is not an object")
        # Tokens/emblems are not deck identities. Older drafts may lack an
        # explicit flag and use uppercase IDs; quarantine those records rather
        # than inferring a native ID or accidentally admitting them to decks.
        explicit_auxiliary = row.get("token") is True or str(row.get("kind")).upper() in ("TOKEN", "EMBLEM")
        try:
            identity(row, f"{path}: cards[{index}]")
            invalid = False
        except ValueError:
            invalid = True
        if explicit_auxiliary or invalid:
            auxiliary.append({"set": code, "row": index, "id": row.get("id"), "name": row.get("name"),
                              "status": "explicit_auxiliary" if explicit_auxiliary else "identity_review"})
            continue
        # Exclude only the identity fields: differing mechanics, descriptors,
        # ordering, or source schema remain distinct until expressly reviewed.
        payload = {key: value for key, value in row.items() if key not in ("id", "name")}
        rows.append({"set": code, "row": index, "id": row["id"], "name": row["name"],
                     "definition_sha256": canonical_hash([data["schema_version"], payload])})
    return {"code": code, "path": str(path), "sha256": sha256(source.encode("utf-8")).hexdigest(),
            "schema_version": data["schema_version"], "rows": rows, "auxiliary": auxiliary}


def verify_aliases(aliases, live, occurrences):
    """Allow explicit, flat aliases only between equal display identities."""
    if not isinstance(aliases, dict):
        raise ValueError("aliases must be an object mapping draft ID to canonical ID")
    live_keys = {row["id"] for row in live}
    draft_keys = {row["id"] for row in occurrences}
    labels = defaultdict(set)
    for row in [*live, *occurrences]:
        labels[row["id"]].add(row["name"].casefold())
    for source, target in aliases.items():
        if (not isinstance(source, str) or not isinstance(target, str)
                or source == target or target in aliases
                or source in live_keys or source not in draft_keys
                or target not in labels):
            raise ValueError(f"invalid alias: {source!r} -> {target!r}")
        if len(labels[source]) != 1 or labels[source] != labels[target]:
            raise ValueError(f"alias names disagree: {source!r} -> {target!r}")
    return dict(aliases)


def build_index(live, sets, aliases=None):
    """Build deterministic metadata without changing generated catalogs."""
    if not sets:
        raise ValueError("at least one set is required")
    if len({entry["code"] for entry in sets}) != len(sets):
        raise ValueError("duplicate set code")
    if len({Path(entry["path"]).resolve() for entry in sets}) != len(sets):
        raise ValueError("duplicate set input path")

    known_keys, known_names = set(), set()
    for expected, row in enumerate(live, 1):
        key, label = identity(row, "live catalog")
        if (type(row.get("native_id")) is not int or row["native_id"] != expected
                or key in known_keys or label in known_names):
            raise ValueError("live catalog identity order is invalid")
        known_keys.add(key)
        known_names.add(label)

    occurrences = [row for entry in sets for row in entry["rows"]]
    auxiliary = [row for entry in sets for row in entry["auxiliary"]]
    aliases = verify_aliases({} if aliases is None else aliases, live, occurrences)

    # Connected components by canonical ID OR normalized name. A transitive
    # identity collision is one review group, even when it spans several sets.
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def link(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    def id_node(row):
        return ("id", aliases.get(row["id"], row["id"]))

    for row in [*live, *occurrences]:
        link(id_node(row), ("name", row["name"].casefold()))

    groups = defaultdict(lambda: {"live": [], "drafts": []})
    for row in live:
        groups[find(id_node(row))]["live"].append(row)
    for row in occurrences:
        groups[find(id_node(row))]["drafts"].append(row)

    entries = []
    for group in groups.values():
        members, installed = group["drafts"], group["live"]
        if not members:
            continue
        keys = sorted({id_node(row)[1] for row in [*members, *installed]})
        labels = sorted({row["name"].casefold() for row in [*members, *installed]})
        memberships = Counter(row["set"] for row in members)
        variants = sorted({row["definition_sha256"] for row in members})
        collision = len(keys) != 1 or len(labels) != 1 or len(installed) > 1
        divergent = len(variants) > 1
        if collision:
            status = "identity_conflict"
        elif installed:
            # Existing executable identity is usable; body equality with the
            # draft has NOT been proved. A divergent draft remains a warning.
            status = "installed"
        elif divergent:
            status = "definition_conflict"
        else:
            status = "uninstalled"
        native = installed[0] if status == "installed" else None
        entries.append({
            "canonical_id": keys[0] if not collision else None,
            "ids": keys, "names": sorted({row["name"] for row in [*members, *installed]}),
            "status": status, "native_id": native["native_id"] if native else None,
            "draft_definition_conflict": divergent,
            "definition_variant_count": len(variants),
            "exact_cross_set_reprint": len(memberships) > 1 and not collision and not divergent,
            "sets": sorted(memberships), "same_set_duplicate_rows": sum(n - 1 for n in memberships.values()),
            "occurrences": sorted(members, key=lambda row: (row["set"], row["row"])),
        })
    entries.sort(key=lambda row: (row["ids"], row["names"]))
    by_set = {}
    for entry in sorted(sets, key=lambda item: item["code"]):
        code = entry["code"]
        subset = [row for row in entries if code in row["sets"]]
        counts = Counter(row["status"] for row in subset)
        by_set[code] = {"records": len(entry["rows"]) + len(entry["auxiliary"]),
                        "deck_candidate_records": len(entry["rows"]),
                        "auxiliary_records": len(entry["auxiliary"]), "identities": len(subset),
                        "status_counts": dict(sorted(counts.items())),
                        "installed_native_ids": sorted(row["native_id"] for row in subset
                                                       if row["native_id"] is not None)}
    counts = Counter(row["status"] for row in entries)
    return {
        "index_version": 1, "live_count": len(live), "live_identity_sha256": identity_sha256(live),
        "sources": [{key: value for key, value in entry.items() if key not in ("rows", "auxiliary")}
                    for entry in sorted(sets, key=lambda item: item["code"])],
        "aliases": dict(sorted(aliases.items())),
        "counts": {"records": len(occurrences) + len(auxiliary),
                   "deck_candidate_records": len(occurrences), "auxiliary_records": len(auxiliary),
                   "identity_review_records": sum(row["status"] == "identity_review" for row in auxiliary),
                   "identity_groups": len(entries),
                   "status_counts": dict(sorted(counts.items())),
                   "cross_set_groups": sum(len(row["sets"]) > 1 for row in entries),
                   "exact_cross_set_reprints": sum(row["exact_cross_set_reprint"] for row in entries),
                   "draft_definition_conflicts": sum(row["draft_definition_conflict"] for row in entries),
                   "same_set_duplicate_rows": sum(row["same_set_duplicate_rows"] for row in entries)},
        "sets": by_set, "entries": entries,
        "auxiliary_rows": sorted(auxiliary, key=lambda row: (row["set"], row["row"])),
        "runtime_semantics": "not_validated", "neural_encoding": "unchanged",
    }


def select_pool(index, codes):
    """Return one installed native ID per resolved canonical identity."""
    codes = list(codes)
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("select at least one unique set")
    unknown = set(codes) - index["sets"].keys()
    if unknown:
        raise ValueError(f"unknown sets: {', '.join(sorted(unknown))}")
    selected = set(codes)
    members = [row for row in index["entries"] if selected.intersection(row["sets"])]
    unresolved = [{"ids": row["ids"], "names": row["names"], "status": row["status"],
                   "sets": sorted(selected.intersection(row["sets"]))}
                  for row in members if row["native_id"] is None]
    ids = sorted({row["native_id"] for row in members if row["native_id"] is not None})
    auxiliary = [row for row in index["auxiliary_rows"] if row["set"] in selected]
    reviews = sum(row["status"] == "identity_review" for row in auxiliary)
    return {"sets": sorted(codes), "native_ids": ids, "available_count": len(ids),
            "unresolved": unresolved, "unresolved_count": len(unresolved),
            "installed_with_draft_conflicts": sum(row["native_id"] is not None and
                                                   row["draft_definition_conflict"] for row in members),
            "auxiliary_rows": auxiliary, "identity_review_count": reviews,
            "complete": not unresolved and not reviews,
            "live_identity_sha256": index["live_identity_sha256"],
            "deck_legality": "not_validated"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--set", dest="sets", action="append", required=True, metavar="CODE=PATH")
    parser.add_argument("--select", action="append", default=[], metavar="CODE")
    parser.add_argument("--aliases", type=Path, help="reviewed JSON mapping of draft ID to canonical ID")
    parser.add_argument("--installed-only", action="store_true", help="permit an explicitly incomplete pool")
    parser.add_argument("--output", type=Path, required=True, help="fresh report directory")
    args = parser.parse_args()
    native, output = args.native_root.resolve(), args.output.resolve()
    if output.exists() or output == native or native in output.parents:
        parser.error("output must be fresh and outside the native source tree")
    try:
        sources = []
        for spec in args.sets:
            code, sep, path = spec.partition("=")
            if not sep or not path:
                raise ValueError("--set must use CODE=PATH")
            sources.append(load_set(code, Path(path)))
        aliases = json.loads(args.aliases.read_text(encoding="utf-8-sig"),
                             object_pairs_hook=reject_duplicate_keys,
                             parse_constant=reject_nonfinite) if args.aliases else {}
        live = identity_rows(native, read_catalogs(native / "generated"))
        index = build_index(live, sources, aliases)
        pool = select_pool(index, args.select or sorted(index["sets"]))
        output.mkdir(parents=True)
        for name, value in (("set_index.json", index), ("selected_pool.json", pool)):
            (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
        print(output / "selected_pool.json")
        print(f"available={pool['available_count']} unresolved={pool['unresolved_count']}")
        return int(not pool["complete"] and not args.installed_only)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"set index error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
