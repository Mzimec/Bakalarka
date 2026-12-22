"""Streaming paired diagnostics for the exact value-head input along sampled search."""

from collections import Counter, defaultdict

import numpy as np

from leaf_distribution import Reservoir, STAGES, STATUSES, describe, stage, phase_name, decision_name

PATH_STAGES = ("live_export", "live_search", "sampled_root", "first_edge", "final_leaf", "first_atomic")
PATH_STATUSES = STATUSES + ("terminal_state",)

GROUP_NAMES = tuple(f"{seat}_{zone}" for seat in ("self", "opponent")
                    for zone in ("hand", "battlefield", "stack", "graveyard", "exile")) + ("self_player_deck", "opponent_player_deck")


def input_blocks(global_width, hidden):
    """Layout exactly as consumed by encode_board's final state-layer projection."""
    if global_width < 1 or hidden < 1:
        raise ValueError("Invalid input widths")
    offset = global_width
    blocks = {"globals": slice(0, offset)}
    for group in GROUP_NAMES:
        blocks[group] = slice(offset, offset + hidden)
        offset += hidden
    blocks["group_counts"] = slice(offset, offset + len(GROUP_NAMES))
    offset += len(GROUP_NAMES)
    blocks["relations"] = slice(offset, offset + hidden)
    offset += hidden
    blocks["relation_count"] = slice(offset, offset + 1)
    return blocks, offset + 1


class PairStats:
    """Bounded quantile samples; counts and means across *all* observed pairs."""
    def __init__(self, capacity, seed):
        self.sample = Reservoir(capacity, seed)
        self.attempts = Counter()
        self.sums = None
        self.maxima = None
        self.global_delta = None

    def add(self, before, after):
        self.attempts[(before["status"], after["status"])] += 1
        if before["status"] != "ok" or after["status"] != "ok":
            return
        if before["viewer"] != after["viewer"]:
            raise ValueError("A path unexpectedly changed value perspective")
        gb, ga = before["global_width"], after["global_width"]
        if gb != ga:
            raise ValueError("Global input width changed within a pair")
        h = len(before["embedding"])
        blocks, width = input_blocks(gb, h)
        delta = np.asarray(after["inputs"]) - np.asarray(before["inputs"])
        if delta.shape != (width,) or len(after["embedding"]) != h:
            raise ValueError("Incompatible input vectors")
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        row = dict(embedding_rms=rms(after["embedding"] - before["embedding"]),
                   value_abs_delta=abs(after["value"] - before["value"]),
                   value_signed_delta=after["value"] - before["value"],
                   **{name: rms(delta[sl]) for name, sl in blocks.items()})
        if self.sums is None:
            self.sums = Counter()
            self.maxima = {key: -np.inf for key in row}
            self.global_delta = np.zeros(gb)
        self.sums.update(row)
        for key, value in row.items():
            self.maxima[key] = max(self.maxima[key], value)
        self.global_delta += np.abs(delta[:gb])
        self.sample.add(row)

    def report(self):
        n = self.sample.seen
        result = dict(attempts=sum(self.attempts.values()), comparable=n,
                      statuses={f"{a}/{b}": count for (a,b), count in sorted(self.attempts.items())},
                      quantile_sample=len(self.sample.rows))
        if not n:
            return result
        result["delta"] = {key: dict(**{k: v for k, v in describe([r[key] for r in self.sample.rows]).items()
                                          if k not in ("mean", "maximum", "count")},
                                     count=n, mean=self.sums[key] / n, maximum=self.maxima[key])
                           for key in self.sums}
        result["top_global_columns"] = [
            dict(column=int(i), mean_absolute_delta=float(self.global_delta[i] / n))
            for i in np.argsort(-self.global_delta, kind="stable")[:12]]
        return result


class PathDiagnostics:
    """Match only events from the same search/world/trajectory, never across games."""
    def __init__(self, capacity, seed):
        self.capacity, self.seed = capacity, seed
        self.pairs = {}
        self.context = Counter()
        self.root_id = None
        self.live = {}
        self.worlds = {}
        self.first = {}
        self.atomic = {}

    def reset_game(self):
        self.finish_root()
        self.root_id, self.live, self.worlds, self.first, self.atomic = None, {}, {}, {}, {}

    def finish_root(self):
        if self.first or self.atomic:
            raise ValueError("Unpaired first-edge/atomic observations at search boundary")

    def pair(self, name, before, after):
        # Keep root-level stages fixed across a transition that crosses a turn band.
        band = STAGES[stage(before["root_turn"])]
        context = ("actor" if after["viewer"] == after["actor"] else "non_actor")
        edge_scope = ("single" if after["atomic_advances"] == 1 else "compound"
                      if after["atomic_advances"] > 1 else "root")
        for key in ((name, "all"), (name, band), (name, f"{band}/{context}/{edge_scope}")):
            if key not in self.pairs:
                self.pairs[key] = PairStats(self.capacity, self.seed + len(self.pairs))
            self.pairs[key].add(before, after)

    def add(self, row):
        name = row["path_stage"]
        root = row["root_id"]
        if root != self.root_id:
            self.finish_root()
            self.root_id, self.live, self.worlds, self.first, self.atomic = root, {}, {}, {}, {}
        self.context[(name, STAGES[stage(row["turn"])], phase_name(row["phase"]),
                      decision_name(row["decision"]), "actor" if row["viewer"] == row["actor"] else "non_actor",
                      row["status"])] += 1
        if name == "live_export":
            if self.live:
                raise ValueError("Duplicate live export")
            self.live[name] = row
        elif name == "live_search":
            self.pair("export_to_search", self.live["live_export"], row)
            self.live[name] = row
        elif name == "sampled_root":
            world = row["world_index"]
            if world in self.worlds:
                raise ValueError("Duplicate sampled world")
            self.pair("search_to_sampled", self.live["live_search"], row)
            self.worlds[world] = row
        elif name == "first_atomic":
            key = row["world_index"], row["trajectory"]
            if key in self.atomic:
                raise ValueError("Duplicate first-atomic observation")
            self.pair("sampled_to_atomic", self.worlds[key[0]], row)
            self.atomic[key] = row
        elif name == "first_edge":
            key = row["world_index"], row["trajectory"]
            if row["atomic_advances"] > 1:
                self.pair("atomic_to_edge", self.atomic.pop(key), row)
            if key in self.first:
                raise ValueError("Duplicate first-edge observation")
            self.pair("sampled_to_first", self.worlds[key[0]], row)
            self.first[key] = row
        elif name == "final_leaf":
            key = row["world_index"], row["trajectory"]
            self.pair("first_to_leaf", self.first.pop(key), row)
            self.pair("sampled_to_leaf", self.worlds[key[0]], row)
        else:
            raise ValueError(f"Unknown path stage: {name}")

    def report(self):
        self.finish_root()
        transitions = defaultdict(dict)
        for (name, context), stats in sorted(self.pairs.items()):
            transitions[name][context] = stats.report()
        return dict(transitions=dict(transitions),
                    attempts=[dict(path_stage=a, turn_band=b, phase=c, decision=d, perspective=e, status=f, count=n)
                              for (a,b,c,d,e,f), n in sorted(self.context.items())])
