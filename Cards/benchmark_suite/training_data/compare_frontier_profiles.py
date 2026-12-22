"""Compare P57/P58 frozen-root profile runs, refusing changes in fixed search work."""
import argparse
import json
from pathlib import Path


def load(path, name):
    return json.loads((path / name).read_text())


def compare(before, after):
    if load(before, "corpus.json") != load(after, "corpus.json"):
        raise ValueError("Frozen corpora differ")
    def index(path):
        rows = load(path, "searches.json")
        return {(r["root"], r["iterations"], r["ms"], r["profiled"]): r for r in rows}
    left, right = index(before), index(after)
    if left.keys() != right.keys():
        raise ValueError("Search schedules differ")
    for key, a in left.items():
        b = right[key]
        if a["ms"]:
            continue
        for field in ("visits", "frontier", "depth", "world_loads", "tree_vector_bytes"):
            if a.get(field) != b.get(field):
                raise ValueError(f"{key}: changed {field}")
    old, new = load(before, "summary.json"), load(after, "summary.json")
    rows = []
    for key, a in old.items():
        b = new[key]
        r = dict(budget=key, before_nodes_s=a["nodes_s"], after_nodes_s=b["nodes_s"],
                 throughput_change_pct=100*(b["nodes_s"]/a["nodes_s"]-1))
        if "stages" in a:
            for stage in ("board", "observe_view", "forward"):
                x, y = a["stages"][stage], b["stages"][stage]
                if x["calls"] != y["calls"]:
                    raise ValueError(f"{key}: changed {stage} calls")
                r[stage+"_time_change_pct"] = 100*(y["ns"]/x["ns"]-1)
        rows.append(r)
    return dict(fixed_searches_checked=sum(not r["ms"] for r in left.values()), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2))
