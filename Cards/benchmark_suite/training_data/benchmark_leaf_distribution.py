"""Compare archived value-training roots with exact native MCTS leaf embeddings.

Uses the original DLL to decode archived data and a separately built diagnostic DLL
for search. Neither checkpoint nor dataset is modified. Schema 5 MSE models only.
"""

import argparse
from collections import Counter, defaultdict
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from time import perf_counter

from benchmark_fitting import archived_inputs, positive_int, write_report


LEAF_FIELDS = ("turn", "phase", "decision", "viewer", "actor", "root_id", "root_turn", "root_phase",
               "root_decision", "trajectory", "world_index", "tree_depth", "first_edge", "status")


class LeafEmbedding(c.Structure):
    _fields_ = [(name, c.c_int32) for name in LEAF_FIELDS] + [
        ("material", c.c_double), ("neural", c.c_double),
        ("embedding", c.POINTER(c.c_double)), ("embedding_size", c.c_size_t)]


EmbeddingObserver = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(LeafEmbedding))


def root_sample(args, native, semantics, model, split):
    from leaf_distribution import Reservoir, STAGES, stage, phase_name, decision_name, finite_matrix, embedding_values

    np = native.np
    paths = sorted(args.data.glob(f"{split}-*.npz"))
    reservoirs = [Reservoir(args.roots_per_stage, args.sample_seed + 10 * (split == "validation") + i)
                  for i in range(len(STAGES))]
    populations, seeds, shard_rows = Counter(), set(), defaultdict(list)
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            turns, phases, decisions = (archive[name] for name in ("turn", "phase", "decision"))
            weights = archive["value_weight"] if "value_weight" in archive else np.ones(len(turns))
            seeds.update(map(int, archive["seeds"]))
            for i in np.flatnonzero(weights > 0):
                band = stage(int(turns[i]))
                populations[(band, int(phases[i]), int(decisions[i]))] += 1
                reservoirs[band].add((path, int(i)))
    for band, reservoir in enumerate(reservoirs):
        for path, index in reservoir.rows:
            shard_rows[path].append((band, index))
    if not shard_rows:
        raise ValueError(f"No value-supervised {split} positions in {args.data}")
    rows = [[] for _ in STAGES]
    for path, selected in sorted(shard_rows.items()):
        shard = native.Shard(path, semantics, schema=5)
        for start in range(0, len(selected), args.batch_size):
            part = selected[start:start + args.batch_size]
            batch = native.from_shards([(shard, i) for _, i in part], model.groups)
            features = batch.features.copy()
            # Same value-only forward path used by benchmark_frozen_value.py.
            for name in ("actions", "arguments", "asource", "aowners", "abundles", "gowners",
                         "gsource", "gtarget", "gbundles", "parents"):
                features[name] = features[name][:0]
            features["counts"] = np.zeros_like(features["counts"])
            hidden = finite_matrix(model._forward(features)["hs"], split)
            if hidden.shape[0] != len(part):
                raise ValueError("Packed encoder returned an unexpected batch size")
            values = embedding_values(hidden, model.weights["wv"], model.weights["bv"][0])
            for j, (band, i) in enumerate(part):
                rows[band].append(dict(embedding=hidden[j].copy(), value=float(values[j]),
                                       **{name: int(shard.data[name][i]) for name in
                                          ("turn", "phase", "decision", "seeds", "seats", "decision_id")},
                                       outcome=float(shard.data["outcome"][i]),
                                       shard=path.name, row=i))
        del shard
    report = {name: dict(eligible=reservoirs[i].seen, sampled=len(rows[i]),
                         by_phase_decision={f"{phase_name(phase)}/{decision_name(decision)}": count
                                            for (band, phase, decision), count in sorted(populations.items()) if band == i})
              for i, name in enumerate(STAGES)}
    return rows, seeds, report


def bind_probe(native, name, observer):
    play = getattr(native._library, name)
    play.argtypes = (c.POINTER(native._GameConfig), c.POINTER(native._Agent), c.c_int, c.c_int,
                     c.POINTER(native._Report), c.POINTER(native.CandidateSearchOptions), observer, c.c_void_p)
    play.restype = c.c_int
    return play


def report_identity(report):
    return dict(status=int(report.status), turn=int(report.turn), lost_players=int(report.lost_players),
                **{name: list(getattr(report, name)) for name in ("decisions", "searches", "trajectories", "advances")})


def score_digest_update(digest, leaf):
    digest.update(struct.pack("<4i2d", leaf.turn, leaf.phase, leaf.decision, leaf.viewer, leaf.material, leaf.neural))


def leaf_sample(args, native, manifest, width, archived_seeds):
    from benchmark_search_leaves import Leaf, Observer
    from evaluate_native_prior import BOUNDED_FINAL_NEURAL_VALUE
    from leaf_distribution import (Reservoir, BranchDiagnostics, STATUSES, STAGES, stage, phase_name, decision_name)

    np = native.np
    budget = (args.worlds, args.iterations, args.depth, args.settlement)
    native.initialize(args.library, args.model, budget, True, schema=5)
    play = bind_probe(native, "cards_play_candidate_embedding_probe", EmbeddingObserver)
    old_play = bind_probe(native, "cards_play_candidate_leaf_probe", Observer) if args.check_legacy else None
    agents = (native._Agent * 2)(*[native._Agent(BOUNDED_FINAL_NEURAL_VALUE, 3, *budget, native._encoder) for _ in range(2)])
    options = (native.CandidateSearchOptions * 2)(*[native.CandidateSearchOptions(0, 0, 1) for _ in range(2)])
    samples = [Reservoir(args.leaves_per_stage, args.sample_seed + 100 + i) for i in range(len(STAGES))]
    counters, games, failures, context_counts = Counter(), [], Counter(), Counter()
    parity = None
    open_lists = bool(manifest.get("open_lists", False))
    schedule = [(colors, args.seed + 10_000 * i + repeat, starter)
                for i, colors in enumerate(native.PAIRINGS)
                for repeat in range(args.pairs_per_matchup) for starter in (0, 1)]
    if max(seed for _, seed, _ in schedule) >= 2**32 or args.pairs_per_matchup >= 10_000:
        raise ValueError("Probe seed schedule overflows uint32 or repeats between matchups")
    if any(seed in archived_seeds for _, seed, _ in schedule):
        raise ValueError("Probe seed overlaps with an archived game; choose an independent --seed")
    for index, (colors, seed, starter) in enumerate(schedule):
        matchup = "/".join(colors)
        game = native.create_game(colors, seed, starter, open_lists)
        report = native._Report()
        game_counts, game_failures, errors = Counter(), Counter(), []
        branches = BranchDiagnostics()
        digest = sha256()
        started = perf_counter()

        @EmbeddingObserver
        def observe(_, pointer):
            if errors:
                return
            try:
                leaf = pointer.contents
                if not 0 <= leaf.status < len(STATUSES):
                    raise ValueError(f"Unknown leaf inference status {leaf.status}")
                status = STATUSES[leaf.status]
                band = stage(leaf.turn)
                context = (STAGES[band], phase_name(leaf.phase), decision_name(leaf.decision),
                           "actor" if leaf.viewer == leaf.actor else "non_actor")
                game_counts[status] += 1
                context_counts[context + (status,)] += 1
                if leaf.status:
                    if leaf.embedding_size or bool(leaf.embedding):
                        raise ValueError("Failed leaf unexpectedly exposes an embedding")
                    game_failures[context + (status,)] += 1
                    return
                if not bool(leaf.embedding) or leaf.embedding_size != width:
                    raise ValueError(f"Unexpected leaf embedding width {leaf.embedding_size}; expected {width}")
                if not np.isfinite(leaf.neural) or not np.isfinite(leaf.material):
                    raise ValueError("Nonfinite successful leaf score")
                if index == 0 and args.check_legacy:
                    score_digest_update(digest, leaf)
                branches.add(leaf.root_id, leaf.world_index, leaf.first_edge, leaf.neural, leaf.material, leaf.tree_depth)
                reservoir = samples[band]
                slot = reservoir.reserve()
                if slot is not None:
                    # Native buffer lifetime ends with this call. Copy only retained rows.
                    embedding = np.ctypeslib.as_array(leaf.embedding, shape=(width,)).copy()
                    if not np.isfinite(embedding).all():
                        raise ValueError("Nonfinite sampled embedding")
                    reservoir.store(slot, dict(embedding=embedding, value=leaf.neural, material=leaf.material,
                                               seed=seed, starter=starter, matchup=matchup,
                                               **{name: getattr(leaf, name) for name in LEAF_FIELDS}))
            except Exception as error:
                # Exceptions cannot escape a ctypes void callback. Fail the experiment after the match.
                errors.append(error)

        ok = play(c.byref(game), agents, args.turn_limit, args.decision_limit, c.byref(report), options, observe, None)
        if errors:
            raise errors[0]
        if not ok or not 0 <= report.status <= 3:
            raise RuntimeError(
                f"Embedding probe failed for {matchup}, "
                f"{seed}, starter {starter}; "
                f"native_return={ok}; "
                f"report={report_identity(report)}; "
                f"leaf_attempts={dict(game_counts)}"
            )
        if index == 0 and old_play:
            old_digest = sha256()
            old_count = 0
            old_report = native._Report()
            old_game = native.create_game(colors, seed, starter, open_lists)

            @Observer
            def legacy_observe(_, pointer):
                nonlocal old_count
                score_digest_update(old_digest, pointer.contents)
                old_count += 1

            legacy_ok = old_play(c.byref(old_game), agents, args.turn_limit, args.decision_limit,
                                 c.byref(old_report), options, legacy_observe, None)
            parity = dict(successful_leaves=old_count, embedding_leaves=game_counts["ok"],
                          legacy_sha256=old_digest.hexdigest(), embedding_sha256=digest.hexdigest(),
                          match_report_equal=report_identity(report) == report_identity(old_report))
            if (not legacy_ok or old_count == 0 or old_count != game_counts["ok"]
                    or old_digest.digest() != digest.digest() or not parity["match_report_equal"]):
                raise ValueError(f"Legacy score probe and embedding probe disagree: {parity}")
        counters.update(game_counts)
        failures.update(game_failures)
        games.append(dict(matchup=matchup, seed=seed, starter=starter, **report_identity(report),
                          attempts=dict(game_counts), branch_diagnostics=branches.summarize(args.min_branch_leaves),
                          wall_seconds=perf_counter() - started))
        print(f"Probe {index + 1}/{len(schedule)}: {matchup}, seed {seed}, {game_counts['ok']} embeddings, "
              f"{sum(game_counts.values()) - game_counts['ok']} rejected", flush=True)
    if not counters["ok"]:
        raise ValueError("No successful leaf embeddings were observed")
    total = sum(counters.values())
    report = dict(budget=budget, open_lists=open_lists, games=games, legacy_probe_parity=parity,
                  attempts=dict(counters), failure_fraction=(total - counters["ok"]) / total,
                  by_context=[dict(stage=a, phase=b, decision=d, perspective=p, status=s, count=n)
                              for (a, b, d, p, s), n in sorted(context_counts.items())],
                  failures_by_context=[dict(stage=a, phase=b, decision=d, perspective=p, status=s, count=n)
                                       for (a, b, d, p, s), n in failures.most_common()],
                  stage_samples={name: dict(successful=samples[i].seen, sampled=len(samples[i].rows))
                                 for i, name in enumerate(STAGES)})
    return [sample.rows for sample in samples], report


def arrays(np, rows, width, leaf=False):
    fields = ("turn", "phase", "decision", "value")
    fields += (("viewer", "actor", "root_id", "root_turn", "root_phase", "root_decision", "trajectory",
                "world_index", "tree_depth", "first_edge", "material", "seed", "starter", "matchup") if leaf else
               ("seeds", "seats", "decision_id", "outcome", "shard", "row"))
    floats = {"value", "material", "outcome"}
    strings = {"shard", "matchup"}
    return dict(embedding=np.asarray([row["embedding"] for row in rows], dtype=np.float64).reshape(-1, width),
                **{name: np.asarray([row[name] for row in rows], dtype=str if name in strings else
                                     np.float64 if name in floats else np.int64) for name in fields})


def run(args):
    # Set BLAS thread limits before importing the native training module or NumPy.
    manifest, native, semantics = archived_inputs(SimpleNamespace(data=args.data, library=args.archive_library,
                                                                  threads=args.threads))
    from leaf_distribution import STAGES, analyze_stage, check_value_parity, describe

    np = native.np
    model = native.load_training_model(args.checkpoint)
    if (manifest["schema"] != 5 or native.checkpoint_schema(args.checkpoint, model) != 5
            or model.value_objective != "mse" or model.stack_context != manifest.get("stack_context", "none")):
        raise ValueError("Expected the matching Schema 5 MSE archive and checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    # Verify exact weights and encoding options, not just filenames or schema numbers.
    export = args.output / "verified-reference.pv"
    native.export_tactical(model, export, manifest["feature_flags"] | 1, 5)
    if native.digest(export) != native.digest(args.model):
        raise ValueError("Checkpoint and native model export are not identical")
    model.configure_fitting("combined", semantics)
    width = model.weights["wv"].size
    if model.weights["wv"].shape != (width,):
        raise ValueError("Expected a scalar linear+tanh value head")
    started = perf_counter()
    train, train_seeds, train_report = root_sample(args, native, semantics, model, "train")
    print("Sampled archived training roots", flush=True)
    validation, valid_seeds, validation_report = root_sample(args, native, semantics, model, "validation")
    print("Sampled archived validation roots", flush=True)
    roots_seconds = perf_counter() - started
    leaves, leaf_report = leaf_sample(args, native, manifest, width, train_seeds | valid_seeds)
    all_arrays, stages, parity = {}, {}, []
    for i, label in enumerate(STAGES):
        t, v, l = arrays(np, train[i], width), arrays(np, validation[i], width), arrays(np, leaves[i], width, True)
        for split, data in (("train", t), ("validation", v), ("leaves", l)):
            for name, value in data.items():
                all_arrays[f"{split}_{i}_{name}"] = value
        if len(l["embedding"]):
            parity.append(check_value_parity(l["embedding"], l["value"], model.weights["wv"], model.weights["bv"][0]))
        stages[label] = analyze_stage(t, v, l, args.minimum_group)
    np.savez_compressed(args.output / "embeddings.npz", **all_arrays)
    branch_rows = [game["branch_diagnostics"] for game in leaf_report["games"]]
    pairs = sum(row["comparable_pairs"] for row in branch_rows)
    disagreements = sum(row["disagreements"] for row in branch_rows)
    report = dict(schema_version=1, data=str(args.data), dataset_sha256=native.digest(args.data / "dataset.json"),
                  archive_library_sha256=native.digest(args.archive_library), library_sha256=native.digest(args.library),
                  checkpoint_sha256=native.digest(args.checkpoint), model_sha256=native.digest(args.model),
                  hidden_width=width, seed=args.seed, sample_seed=args.sample_seed, roots_seconds=roots_seconds,
                  wall_seconds=perf_counter() - started, minimum_group=args.minimum_group,
                  min_branch_leaves=args.min_branch_leaves, roots_per_stage=args.roots_per_stage,
                  leaves_per_stage=args.leaves_per_stage, archive_train=train_report, archive_validation=validation_report,
                  archive_seed_overlap=len(train_seeds & valid_seeds), leaf_probe=leaf_report,
                  native_embedding_value_max_error=max(parity), distribution=stages,
                  branch_diagnostics=dict(roots=sum(row["roots"] for row in branch_rows), comparable_pairs=pairs,
                                          disagreements=disagreements, disagreement_fraction=disagreements / pairs if pairs else None,
                                          game_disagreement_fraction=describe([row["disagreement_fraction"] for row in branch_rows
                                                                               if row["disagreement_fraction"] is not None])),
                  interpretation=["Uniform reservoir sampling of eligible archived rows and successful leaf visits separately per turn band.",
                                  "Compare same-decision, viewer-is-actor slices first; non-actor slices differ in perspective.",
                                  "Distances are raw RMS in the fixed embedding space. Validation p95 is empirical, not a significance threshold.",
                                  "Leaf visit frequencies are correlated; stage caps alter aggregate proportions.",
                                  "Branch means compare successful visited leaves for the same root and sampled world, not true action Q-values.",
                                  "Failed leaf attempts and terminal leaves have no comparable embeddings; no terminal labels are assigned to leaves.",
                                  "Archive includes positive value_weight positions; target values may be soft if the archive permits cutoffs."])
    write_report(args.output / "summary.json", report)
    print(f"Wrote {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive-library", "library", "data", "checkpoint", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("seed", 3482051400), ("sample-seed", 71), ("threads", 4), ("batch-size", 64),
                          ("worlds", 4), ("iterations", 128), ("depth", 12), ("settlement", 8),
                          ("turn-limit", 50), ("decision-limit", 8000), ("pairs-per-matchup", 1),
                          ("roots-per-stage", 2048), ("leaves-per-stage", 4096), ("minimum-group", 32),
                          ("min-branch-leaves", 4)):
        parser.add_argument(f"--{name}", type=positive_int, default=default)
    parser.add_argument("--check-legacy", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
