"""P33b: compact comparison of matched behavior lanes from benchmark_value_path."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


MODES = ("teacher", "learner", "mixed")
STAGES = ("turns-1-10", "turns-11-25", "turns-26+")
PATHS = ("live_export", "live_search", "sampled_root", "first_atomic", "first_edge", "final_leaf")


def support_cell(cell):
    return dict(sample=cell["counts"]["leaves"], available=cell["available"],
                above_p95=cell.get("leaf_fraction_above_p95"),
                median_distance=(cell.get("leaf_distance") or {}).get("median"),
                threshold=cell.get("validation_p95_threshold"))


def compare(reports):
    base = reports["teacher"]
    identity = ("dataset_sha256", "archive_library_sha256", "library_sha256",
                "checkpoint_sha256", "diagnostic_model_sha256", "teacher_sha256",
                "seed", "sample_seed", "hidden_width", "archive_train", "archive_validation",
                "collection_budget", "collection_candidate_mode", "sampling")
    settings = ("budget", "stride", "open_lists", "candidate_mode", "candidate_settings",
                "strict_neural", "match_limits")
    expected = {"teacher": {("teacher","teacher")}, "learner": {("learner","learner")},
                "mixed": {("teacher","learner"),("learner","teacher")}}
    schedule = None
    outcome = {}
    supports = {}
    for mode in MODES:
        report = reports[mode]
        probe = report["probe"]
        if report["schema_version"] != 2 or probe["behavior_mode"] != mode:
            raise ValueError(f"{mode}: not a P33b behavior report")
        if (any(report[key] != base[key] for key in identity)
                or any(probe[key] != base["probe"][key] for key in settings)):
            raise ValueError(f"{mode}: archive, model, or search configuration mismatch")
        forward = report["archive_forward_control"]
        if (forward["rows"] != base["archive_forward_control"]["rows"]
                or any(not 0 <= v <= 1e-10 for k,v in forward.items() if k != "rows")):
            raise ValueError(f"{mode}: archive forward control failed")
        if not 0 <= probe["native_embedding_value_max_error"] <= 1e-10:
            raise ValueError(f"{mode}: diagnostic forward control failed")
        controls = probe["independent_trace_controls"]
        if ({tuple(c["seat_roles"]) for c in controls} != expected[mode]
                or not all(c["action_trace_equal"] and c["match_report_equal"] for c in controls)):
            raise ValueError(f"{mode}: missing or failed production parity control")
        games = probe["games"]
        actual = [(g["matchup"],g["seed"],g["starter"],tuple(g["seat_roles"])) for g in games]
        contexts = {x[:3] for x in actual}
        if len(set(actual)) != len(actual) or set(actual) != {
                (*context,roles) for context in contexts for roles in expected[mode]}:
            raise ValueError(f"{mode}: incomplete or duplicate seat assignments")
        if schedule is None:
            schedule = contexts
        if not schedule or contexts != schedule:
            raise ValueError(f"{mode}: nonmatching seed/matchup/starter schedule")
        counts, wins, work = Counter(), Counter(), Counter()
        for g in games:
            counts[("win","draw","turn_limit","decision_limit")[g["status"]]] += 1
            if g["status"] == 0:
                winner = {1:1,2:0}[g["lost_players"]]
                wins[g["seat_roles"][winner]] += 1
            for seat in (0,1):
                for name,value in g["decision_trace"]["neural_work"][seat].items():
                    work[f'{g["seat_roles"][seat]}/{name}'] += value
        outcome[mode] = dict(games=len(games), outcomes=dict(counts), wins=dict(wins),
                             median_turn=median(g["turn"] for g in games),
                             behavior_work=dict(work),
                             embedding_value_error=probe["native_embedding_value_max_error"],
                             action_trace_controls=controls)
        supports[mode] = {}
        for band in STAGES:
            supports[mode][band] = {}
            for path in PATHS:
                cell=report["support"][band][path]
                supports[mode][band][path] = dict(successful=cell["successful"],
                    all_requests=support_cell(cell["all_requests"]),
                    viewer_is_actor=support_cell(cell["viewer_is_actor"]),
                    by_viewer_behavior={role: support_cell(data["viewer_is_actor"])
                                        for role,data in cell["by_viewer_behavior"].items()})
    return dict(schema_version=1, identity={key:base[key] for key in identity
                                          if key not in ("archive_train","archive_validation")},
                settings={key:base["probe"][key] for key in settings},
                matched_contexts=len(schedule), outcomes=outcome, support=supports,
                notes=["All support distances use the same learner, archive and empirical validation p95.",
                       "The mixed lane crosses both seat assignments within each seed/starter context.",
                       "Capped games are counted and sampled, not treated as wins or losses.",
                       "Position-weighted support is descriptive; longer games may contribute more observations.",
                       "The matched ranked arena is not a reproduction of the strict completed-Q collection."])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Directory with teacher/, learner/, mixed/ summary.json files")
    args=parser.parse_args()
    reports={mode:json.loads((args.root/mode/"summary.json").read_text(encoding="utf-8")) for mode in MODES}
    result=compare(reports)
    output=args.root/"comparison.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(output)


if __name__=="__main__":
    main()
