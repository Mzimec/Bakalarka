"""Summarize repeated P57/P58/P58b frozen-position runs and enforce fixed-work parity."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles

from compare_frontier_profiles import compare, load


def distribution(numbers):
    if len(numbers)==1:
        return dict(p10=numbers[0], median=numbers[0], p90=numbers[0])
    p10, _, _, _, _, _, _, _, p90 = quantiles(numbers, n=10, method="inclusive")
    return dict(p10=p10, median=median(numbers), p90=p90)


def summarize(paths):
    by_budget = {}
    for budget in load(paths[0], "summary.json"):
        iterations, ms = map(int, budget.split("/"))
        summaries = [load(p, "summary.json")[budget] for p in paths]
        samples = [[r for r in load(p,"searches.json")
                    if (r["iterations"],r["ms"]) == (iterations,ms)] for p in paths]
        plain = [{r["root"]:r for r in sample if not r["profiled"]} for sample in samples]
        roots = {}
        for root in plain[0]:
            group = [p[root] for p in plain]
            roots[root] = dict(latency_ms=median(r["ns"]/1e6 for r in group),
                               new_nodes_s=median(r["frontier"]["expansions"]*1e9/r["ns"] for r in group))
        result = dict(nodes_s=median(s["nodes_s"] for s in summaries), per_root=roots,
                      nodes_s_trials=[s["nodes_s"] for s in summaries])
        for field in ("latency_ms","new_nodes_s"):
            result[field] = distribution([v[field] for v in roots.values()])
        if not ms:
            result["profiling_overhead_pct"] = median(100*(s["instrumented_to_plain"]-1) for s in summaries)
            result["information_view"] = {
                "updates_per_trajectory": median(s["stages"]["observe_view"]["calls"]/(iterations*s["roots"]) for s in summaries),
                "updates_per_macro_action": median(
                    s["stages"]["observe_view"]["calls"]/sum(r["frontier"]["macro_steps"] for r in sample if r["profiled"])
                    for s,sample in zip(summaries,samples,strict=True)),
                "updates_per_expansion": median(
                    s["stages"]["observe_view"]["calls"]/sum(r["frontier"]["expansions"] for r in sample if r["profiled"])
                    for s,sample in zip(summaries,samples,strict=True)),
                "inclusive_ns_per_trajectory": median(s["stages"]["observe_view"]["inclusive_ns"]/(iterations*s["roots"]) for s in summaries),
            }
            if "observe_layout_reused" in summaries[0]["stages"]:
                result["information_view"]["layout_reuse_fraction"] = median(
                    s["stages"]["observe_layout_reused"]["calls"]/s["stages"]["observe_view"]["calls"] for s in summaries)
            def stage_ratio(s, name, field):
                x = s["stages"][name]
                return x[field]/x["calls"]
            result["per_call"] = {name:{
                field:median(stage_ratio(s,name,field) for s in summaries)
                for field in ("ns","inclusive_ns","allocations","allocated_bytes")}
                for name in summaries[0]["stages"] if summaries[0]["stages"][name]["calls"]}
        result["cache_limited_search_fraction"] = median(
            sum(r["depth"]["cache_limited_searches"] for r in p.values())/len(p) for p in plain)
        if "menu_cache" in summaries[0]:
            result["menu_cache"] = {
                name:dict(mean=median(s["menu_cache"][name]["mean"] for s in summaries),
                          max=max(s["menu_cache"][name]["max"] for s in summaries))
                for name in summaries[0]["menu_cache"]}
            result["stop_reason_fractions"] = {name:median(s["stop_reasons"][name]/s["roots"] for s in summaries)
                                               for name in summaries[0]["stop_reasons"]}
            if ms:
                result["budget_utilization"] = median(s["mean_budget_utilization"] for s in summaries)
            else:
                result["stage_contribution"] = {
                    name:dict(percent=median(s["stages"][name]["percent"] for s in summaries),
                              ns_per_expansion=median(s["stages"][name]["ns_per_expansion"] for s in summaries))
                    for name in summaries[0]["stages"]}
        by_budget[budget] = result
    return by_budget


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--versions",nargs="+",default=["p57","p58","p58b"])
    p.add_argument("--repeats",type=int,default=2)
    args = p.parse_args()
    control=args.directory/f"{args.versions[0]}-0"
    result={}
    for version in args.versions:
        runs=[args.directory/f"{version}-{i}" for i in range(args.repeats)]
        for run in runs:
            compare(control,run)
        result[version]=summarize(runs)
    for old_version,new_version in zip(args.versions,args.versions[1:]):
        for budget,row in result[new_version].items():
            baseline = result[old_version][budget]
            paired = [100*(new/old-1) for new,old in zip(row["nodes_s_trials"],baseline["nodes_s_trials"],strict=True)]
            row[f"paired_change_vs_{old_version}_pct"] = dict(trials=paired, **distribution(paired), minimum=min(paired), maximum=max(paired))
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2)
