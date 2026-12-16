"""Audit saved completed-Q probabilities without modifying the dataset."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def audit_shard(path):
    with np.load(path, allow_pickle=False) as data:
        visits = data["visits"]
        target = data["completed_policy"]
        offsets = data["actions_offsets"]
        weights = data["policy_weight"] if "policy_weight" in data else np.ones(len(offsets) - 1)
        if (visits.dtype.kind not in "iu" or (visits < 0).any() or target.shape != visits.shape
                or not np.isfinite(target).all() or (target < 0).any()
                or offsets[0] != 0 or offsets[-1] != len(visits) or np.any(offsets[1:] < offsets[:-1])):
            raise ValueError(f"Invalid target arrays: {path}")
        rows = []
        for i, (low, high) in enumerate(zip(offsets[:-1], offsets[1:])):
            if low == high:
                if weights[i] != 0:
                    raise ValueError(f"Empty policy with nonzero weight: {path}:{i}")
                continue
            n, p = visits[low:high], target[low:high].astype(np.float64)
            if not n.sum() or not np.isclose(p.sum(), 1, atol=1e-6, rtol=0):
                raise ValueError(f"Invalid root normalization: {path}:{i}")
            if not weights[i]:
                continue
            p /= p.sum()
            v = n / n.sum()
            rows.append(dict(width=len(p), coverage=float(np.mean(n > 0)),
                             unvisited_mass=float(p[n == 0].sum()),
                             total_variation=float(np.abs(p - v).sum() / 2),
                             argmax_changed=int(np.argmax(p) != np.argmax(v)),
                             entropy=float(-(p[p > 0] * np.log(p[p > 0])).sum()),
                             visit_entropy=float(-(v[v > 0] * np.log(v[v > 0])).sum()),
                             decision=int(data["decision"][i])))
        return len(offsets) - 1, rows


def summarize(rows):
    fields = ("width", "coverage", "unvisited_mass", "total_variation", "argmax_changed", "entropy", "visit_entropy")
    return dict(policy_positions=len(rows), **{field: mean(r[field] for r in rows) if rows else None for field in fields})


def audit(directory):
    manifest = json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    if not manifest.get("completed_q"):
        raise ValueError("Not a completed-Q dataset")
    report = dict(candidate_mode=manifest["candidate_mode"], completed_q=manifest["completed_q"], splits={})
    for split in ("train", "validation"):
        paths = sorted(directory.glob(f"{split}-*.npz"))
        if not paths:
            raise ValueError(f"Missing {split} shards")
        positions, rows = 0, []
        for path in paths:
            count, samples = audit_shard(path)
            positions += count
            rows.extend(samples)
        if not rows:
            raise ValueError(f"No usable policy positions in {split}")
        report["splits"][split] = dict(shards=len(paths), positions=positions, **summarize(rows),
            by_decision={str(d): summarize([r for r in rows if r["decision"] == d])
                         for d in sorted({r["decision"] for r in rows})})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.data), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
