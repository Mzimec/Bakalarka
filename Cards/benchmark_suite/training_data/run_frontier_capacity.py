"""P59: serial, counterbalanced menu-capacity experiment on frozen roots."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def schedule(names, repeats):
    # Rotate first position and reverse traversal on alternate complete cycles.
    # For two capacities, this is AB, BA, AB, BA, ...
    names = tuple(names)
    if not names or repeats < 1:
        raise ValueError("An experiment requires variants and repetitions")
    if len(names) == 2:
        return [names if rep % 2 == 0 else names[::-1] for rep in range(repeats)]
    orders = []
    for rep in range(repeats):
        shift = rep % len(names)
        order = names if rep // len(names) % 2 == 0 else names[::-1]
        orders.append(order[shift:] + order[:shift])
    return orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--roster-summary", type=Path)
    parser.add_argument("--capacities", nargs="+", type=int, default=[8, 32, 64])
    parser.add_argument("--clock-ms", nargs="+", type=int, default=[500, 1000, 2000, 5000])
    parser.add_argument("--iterations", nargs="+", type=int, default=[2048])
    parser.add_argument("--timed-iterations", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-roots", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--cpu-mask", type=int, help="Optional Windows logical CPU bitmask, shared by every run")
    args = parser.parse_args()
    if len(set(args.capacities))!=len(args.capacities) or len(args.capacities)<2 or any(
            cap<1 or cap>256 for cap in args.capacities):
        parser.error("Provide at least two distinct capacities in 1..256 MiB")
    if args.repeats<1 or args.max_roots<1:
        parser.error("Repetitions and max roots must be positive")
    names = [f"cap{cap}" for cap in args.capacities]
    orders = schedule(names, args.repeats)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"schedule.json").write_text(json.dumps(dict(
        orders=orders, sizes_mib=args.capacities, max_roots=args.max_roots, warmup=args.warmup,
        clocks=args.clock_ms, fixed_iterations=args.iterations, timed_iterations=args.timed_iterations,
        cpu_mask=args.cpu_mask), indent=2))
    here = Path(__file__).resolve().parent
    for rep, order in enumerate(orders):
        for name in order:
            dest = args.output/f"{name}-{rep}"
            cmd = [sys.executable, str(here/"benchmark_frontier_profile.py"),
                   "--library", str(args.library), "--corpus", str(args.corpus), "--output", str(dest),
                   "--menu-cache-mib", name[3:], "--clock-ms", *map(str,args.clock_ms),
                   "--iterations", *map(str,args.iterations), "--timed-iterations", str(args.timed_iterations),
                   "--max-roots", str(args.max_roots), "--warmup", str(args.warmup)]
            for flag, value in (("--cpu-mask",args.cpu_mask), ("--model",args.model), ("--roster-summary",args.roster_summary)):
                if value is not None:
                    cmd += [flag, str(value)]
            with (args.output/f"{name}-{rep}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"Completed {name} repetition {rep+1}/{args.repeats}", flush=True)
    subprocess.run([sys.executable, str(here/"summarize_frontier_ab.py"), str(args.output),
                    "--versions", *names, "--repeats", str(args.repeats),
                    "--output", str(args.output/"comparison.json")], check=True)


if __name__ == "__main__":
    main()
