"""Run counterbalanced, physical-core-pinned Frontier benchmark blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
from pathlib import Path
import struct
import subprocess
import sys


def physical_core_masks():
    # Windows RelationProcessorCore records. Use one logical processor from
    # each physical core so benchmark blocks do not share SMT siblings.
    query = c.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformationEx
    query.argtypes = [c.c_int, c.c_void_p, c.POINTER(c.c_ulong)]
    query.restype = c.c_int
    size = c.c_ulong()
    query(0, None, c.byref(size))
    data = c.create_string_buffer(size.value)
    if not query(0, data, c.byref(size)):
        raise c.WinError(c.get_last_error())
    result = []
    pos = 0
    while pos < size.value:
        kind, length = struct.unpack_from("<II", data, pos)
        mask, group = struct.unpack_from("<QH", data, pos+32)
        if kind == 0 and group == 0 and mask:
            result.append(mask & -mask)
        pos += length
    return sorted(set(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p57", "p58", "p58b", "p58c", "p58d", "p58e", "p59", "corpus", "output"):
        parser.add_argument("--"+name, type=Path, required=name in ("corpus", "output"))
    parser.add_argument("--p59-board-reuse",type=int,choices=range(5))
    args = parser.parse_args()
    if args.p59_board_reuse is not None and not args.p59:
        parser.error("--p59-board-reuse requires --p59")
    if args.p59:
        if not args.p58e or any((args.p57,args.p58,args.p58b,args.p58c,args.p58d)):
            parser.error("Use --p58e and --p59 for the board comparison")
        names = ("p58e", "p59")
        orders = [names, names[::-1], names]
    elif args.p58e:
        if not args.p58d or any((args.p57,args.p58,args.p58b,args.p58c)):
            parser.error("Use --p58d and --p58e for the policy comparison")
        names = ("p58d", "p58e")
        orders = [names, names[::-1], names]
    elif args.p58d:
        if not args.p58c or any((args.p57,args.p58,args.p58b)):
            parser.error("Use --p58c and --p58d for the traversal comparison")
        names = ("p58c", "p58d")
        orders = [names, names[::-1], names]
    else:
        if not all((args.p57,args.p58,args.p58b,args.p58c)):
            parser.error("The original matrix needs --p57, --p58, --p58b and --p58c")
        names = ("p57", "p58", "p58b", "p58c")
        orders = [tuple(names[i] for i in order)
                  for order in ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1), (2,1,3,0))]
    repeats = len(orders)
    masks = physical_core_masks()
    if len(masks) <= repeats:
        raise RuntimeError(f"Need {repeats} separate cores plus one spare for the OS")
    masks = masks[1:repeats+1]
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"schedule.json").open("x", encoding="utf-8") as file:
        json.dump(dict(orders=orders, logical_cpu_masks=masks, clocks=[25,100,500,1000]), file, indent=2)
    here = Path(__file__).resolve().parent
    def block(rep):
        for name in orders[rep]:
            dest = args.output/f"{name}-{rep}"
            with (args.output/f"{name}-{rep}.log").open("x", encoding="utf-8") as log:
                board = ["--board-reuse",str(args.p59_board_reuse)] if name == "p59" and args.p59_board_reuse is not None else []
                subprocess.run([sys.executable,str(here/"benchmark_frontier_profile.py"),
                                "--library",str(getattr(args,name)),"--corpus",str(args.corpus),
                                "--output",str(dest),"--clock-ms","25","100","500","1000",
                                "--cpu-mask",str(masks[rep]),*board], stdout=log, stderr=subprocess.STDOUT,check=True)
            print(f"Completed {name} repetition {rep}", flush=True)
    with ThreadPoolExecutor(max_workers=repeats) as pool:
        list(pool.map(block, range(repeats)))
    subprocess.run([sys.executable, str(here/"summarize_frontier_ab.py"), str(args.output),
                    "--versions",*names,"--repeats",str(repeats),"--output",str(args.output/"comparison.json")], check=True)


if __name__ == "__main__":
    main()
