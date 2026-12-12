# Schema 4 neural work and cached collection

The bounded teacher accepts `--cache-menus` in both the collector and the
generation runner. It uses ranked width-64 combat, separate exact paths
within each sampled world, and the 8 MiB menu payload cap. The flag works
with request-tier randomization and with fixed validation. A cached
generation arena uses the same ranked cache on both seats. The dataset
manifest pins the setting for resume and verification.

## What inference shares

Model load precomputes the printed semantic embeddings. Dynamic deck
profiles cache projected deck entities and relations on the loaded model.
Live relations and requirements still depend on current visible state.

The native encoder builds the board and tactical inputs once per model
call. Action rows and argument trees are encoded in chunks of at most 32
actions to bound temporary storage. The former forward pass recomputed
the state projection and value head on each chunk. The new forward pass
shares the projected entities, semantic inputs, and state embedding after
the first chunk. Arithmetic and summation order within each projection
are preserved. The standalone batched training API performs one state
and action projection per batch.

The policy path scores the distinct atomic components of complete combat
plans once and sums their logits. Bounded payment variants still submit
their first strategic action and split its prior mass across variants.
Action arguments are encoded within their individual action rows.
Grouped combat therefore already shares atomic predictions. The repeated
payment rows and argument trees are separate candidates for profiling.

Policy inference also computes the actor's value. Leaf inference evaluates
the original search player. A timing result can only identify a potential
shared input when the viewer also matches. In nine fixed positions, cached
ranked search made 1,151 successful leaf predictions for 1,050 distinct
same-world action prefixes. Blue–green turn 8 accounted for 57 repeats
and white–black turns 10 and 27 accounted for the other 44. All sampled
white–red leaf predictions had distinct prefixes. Across the nine
positions, 32 unique prefixes appeared in both the policy and leaf
records, but the policy value was never already available when the leaf
call occurred. These are counts from the exact-prefix hash, including
the sample and physical position hash. An extra leaf cache would target
the cheaper positions in this sample.

## Fixed-position results

Each timing cell is the mean of two uninstrumented searches in process
CPU milliseconds at 128 trajectories, with the same model, sampled-world
seed, action prefix, and ranked combat settings. The profiling pass is
separate. Repeating state projection, sharing the state across chunks,
and enabling the ranked menu cache produced identical trajectory
fingerprints on every row.

| Matchup and position | Permanents | Repeat state per chunk | Reuse chunk state | Reuse chunk state + menu cache |
| --- | ---: | ---: | ---: | ---: |
| White–red turn 8 | 14 | 195.3 | 203.1 | 125.0 |
| White–red turn 20 | 28 | 968.8 | 945.3 | 523.4 |
| White–red turn 38 priority | 46 | 1,335.9 | 1,195.3 | 1,062.5 |
| White–red turn 38 combat | 47 | 2,062.5 | 1,414.1 | 1,359.4 |
| White–red turn 44 | 51 | 1,601.6 | 1,546.9 | 1,585.9 |
| Blue–green turn 8 | 11 | 70.3 | 62.5 | 23.4 |
| Blue–green turn 15 | 19 | 148.4 | 187.5 | 101.6 |
| White–black turn 10 | 10 | 117.2 | 101.6 | 39.1 |
| White–black turn 27 | 20 | 703.1 | 656.2 | 250.0 |

The wide combat root and later nodes together used 616 forward chunks.
Chunk reuse reduced state projections from 616 to 447. Positions with
no menu wider than a single chunk provide a timing control. Their work
is identical across the two chunk settings, and their wall and CPU
measurements still vary.

### Forward-pass breakdown

Separate diagnostic scopes record row counts, wall time, and native thread
CPU time. These scopes include per-row clock overhead. Windows thread CPU
accounting has coarse resolution, so zeros in small components indicate
that a tick was not attributed to those scopes. Use the uninstrumented
CPU measurements for the speed comparison and treat small component
times as approximate. Allocation counters measure growth of the forward
workspace vectors and sum the requested capacities of new buffers.
They exclude encoder, search, model-load and allocator metadata and
represent allocations over time rather than peak memory.

| Position | Requirement rows | Requirement CPU | Relation pooling CPU | Argument projection and tree CPU |
| --- | ---: | ---: | ---: | ---: |
| White–red turn 20 | 325,294 | 266 ms | 141 ms | 734 ms |
| White–red turn 38 combat | 926,352 | 1,016 ms | 406 ms | 63 ms |
| White–red turn 44 | 907,472 | 1,359 ms | 344 ms | 188 ms |
| White–black turn 27 | 153,982 | 141 ms | 31 ms | 531 ms |

These are uncached menu searches with chunk state reuse. Requirement-row
projections dominate the two dense late white–red profiles. Argument
projection and aggregation dominate the listed midgame cases. The
global state and final heads account for comparatively little measured
wall time. The turn-44 forward workspace grew 165 times, requesting
3.64 MB of capacity over the entire search.

### Hidden width at identical visible positions

The width diagnostic uses independently initialized Schema 4 weights at
16, 32, and 64 hidden units with identical encoder flags and the same
visible atomic action menu. It measures one warmed forward prediction.
The times are means of 16 calls and exclude feature encoding. Workloads
vary with graph and argument counts even within one fixed width.

| Turn | Entities | Relations | Arguments | Width 16 | Width 32 | Width 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 143 | 454 | 141 | 0.22 ms | 0.53 ms | 1.33 ms |
| 20 | 180 | 1,169 | 213 | 0.61 ms | 1.32 ms | 3.59 ms |
| 38 | 244 | 2,491 | 155 | 1.94 ms | 4.58 ms | 9.94 ms |
| 44 | 263 | 2,764 | 4,114 | 6.35 ms | 13.03 ms | 33.65 ms |

## Reproduce

Use the archived action log and frozen model described in the
[candidate experiments](MCTS_CANDIDATE_EXPERIMENT.md). The capture tool's
`--matchup` and `--seed` options select another archived game when
generating its action log. This sweep used blue–green `141030000` and
white–black `131030000` in addition to white–red `133030006`.

```powershell
$build = 'Cards/artifacts/inference-search-build'
$archive = 'Cards/artifacts/request-search-build'
$lib = "$build/Release/cards_priority.dll"
$model = "$archive/archived-validation-model.pv"
$actions = "$archive/white-red-133030006-actions.jsonl"
cmake -S . -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority_test --parallel 4 -- /nodeReuse:false
ctest --test-dir $build -C Release -R '^cards_priority_test$' --output-on-failure
& "$build/Release/cards_priority_test.exe" --check-hidden-model $model

& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/benchmark_candidate_search.py `
    --library $lib --model $model --actions $actions --profile-inference `
    --turn 8 20 38 44 --iterations 128 --repeats 2 --output "$build/neural-white-red-128.jsonl"
```

Use `--combat --turn 38` for the wide combat root and a fresh output file.
`--width-model` can be repeated to profile additional portable models on
the same atomic root menu. The raw results are under
`Cards/artifacts/inference-search-build/neural-*.jsonl`.
The [cached generation command](TRAINING_COMMANDS.md) starts collection
and writes game wall/CPU timing and model milestones.

## Collection verification

The paired canary ran six tiered training games and four fixed-budget
validation games with the same starting checkpoint and seeds. With
and without the cache, all 163 training examples and 100 validation
examples matched exactly, including visits, Q values, features,
transition labels, and policy/value masks. The game records matched
through their non-timing counters. Mean CPU per training game changed
from 8.18 to 5.42 s and validation from 54.95 to 31.28 s. This
20-turn canary checks the path and provides a paired timing sample.
One weighted fit epoch completed and exported a native checkpoint.

`audit.py` now reads the stored masks and reports policy and value
target counts for early (through turn 8), middle, and late (turn 30
onward) positions. It reports policy targets by matchup and request,
and entity, relation, and argument counts per saved position.
