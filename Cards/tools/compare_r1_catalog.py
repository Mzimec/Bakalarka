"""Compare two complete R1 public-action probes; no silent shared-error pass."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import re

KEY = ("id", "zone", "action", "payment", "target", "second", "cost")
HEADER = (*KEY, "status", "steps", "outcome")


def read_probe(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != HEADER:
            raise ValueError(f"{path}: unexpected CSV header")
        result = {}
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}: malformed probe row")
            key = tuple(int(row[k]) for k in KEY)
            if key in result:
                raise ValueError(f"{path}: duplicate scenario {key}")
            if row["status"] == "ok" and (not row["outcome"] or row["outcome"] == "invalid_permanent"):
                raise ValueError(f"{path}: missing/invalid successful outcome")
            result[key] = (row["status"], int(row["steps"]), row["outcome"])
        if not result:
            raise ValueError(f"{path}: empty probe")
        return result


def reported_counts(path):
    matches = re.findall(r"^semantic_bodies=(\d+) definitions=(\d+)$",
                         path.read_text(encoding="utf-8-sig"), re.M)
    if len(matches) != 1:
        raise ValueError(f"{path}: missing/ambiguous catalog counts")
    return tuple(map(int, matches[0]))


def compare(reference, linked, *, allow_shared_failures=False):
    mismatches, failures, unavailable = [], [], []
    successful = []
    for key in sorted(reference.keys() | linked.keys()):
        a, b = reference.get(key), linked.get(key)
        context = dict(zip(KEY, key))
        if a != b:
            mismatches.append({**context, "reference": a, "linked": b})
        elif a[0] == "ok":
            successful.append(key)
        elif a[0] == "no_source_action":
            unavailable.append(context)
        else:
            failures.append({**context, "status": a[0]})
    status = ("failed" if mismatches or not successful or (failures and not allow_shared_failures)
              else "passed_with_shared_failures" if failures else "passed")
    return {"status": status, "reference_scenarios": len(reference),
            "linked_scenarios": len(linked), "matching_success": len(successful),
            "successful_definitions": len({k[0] for k in successful}),
            "shared_no_source_action": len(unavailable),
            "shared_failure_count": len(failures), "mismatch_count": len(mismatches),
            "shared_failure_types": dict(Counter(x["status"] for x in failures)),
            "no_source_action": unavailable, "shared_failures": failures,
            "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "linked", "reference-log", "linked-log", "stage", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--allow-shared-failures", action="store_true",
                        help="For explicitly isolated diagnostic cases, not admission.")
    args = parser.parse_args()
    try:
        stage = json.loads(args.stage.read_text(encoding="utf-8-sig"))
        definitions, bodies = stage["staged_count"], stage["linked_bodies"]
        counts = reported_counts(args.reference_log), reported_counts(args.linked_log)
        if counts != ((0, definitions), (bodies, definitions)) or bodies <= 0:
            raise ValueError(f"probe/catalog count mismatch: {counts}")
        result = compare(read_probe(args.reference), read_probe(args.linked),
                         allow_shared_failures=args.allow_shared_failures)
        result.update(definitions=definitions, linked_bodies=bodies)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"R1 differential error: {error}\n")
    print(f"{result['status']}: {result['matching_success']} matching scenarios, "
          f"{result['shared_no_source_action']} unavailable, "
          f"{result['shared_failure_count']} shared failures, {result['mismatch_count']} mismatches")
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
