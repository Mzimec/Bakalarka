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
$build = 'Cards/artifacts/sparse-inference-build'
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
    --turn 8 20 38 44 --iterations 128 --repeats 3 --output "$build/neural-white-red-128.jsonl"
```

Use `--combat --turn 38` for the wide combat root and a fresh output file.
`--modes ranked64-repeat ranked64-original ranked64-original-cache`
isolates the earlier shared-board and menu-cache experiment.
`--width-model` can be repeated to profile additional portable models on
the same atomic root menu. The raw results are under
`Cards/artifacts/inference-search-build/neural-*.jsonl`.
The [cached generation command](TRAINING_COMMANDS.md) starts collection
and writes game wall/CPU timing and model milestones.

## Endpoint projections and sparse arguments

The Schema 4 forward pass now projects each live relation endpoint
only when first referenced. The source and target matrices have
separate caches. Ordinary and requirement relations share those
projections. Every relation is still activated and added in the same
order, including repeated rows. Static deck contributions still come
from the model's deck cache.

Action arguments use their own endpoint matrices. Their projections
live for one encoded board, including its subsequent action chunks.
The model also precomputes the argument-layer projection of each
printed semantic bundle on load. The checkpoint format and the
bottom-up argument tree are unchanged.

Native inference writes argument features as ordered column/value
pairs. It emits these directly from the encoder and skips zero-valued
features at emission. Training uses the existing dense feature export.
The raw batch API and models older than Schema 4 use their existing
arithmetic. Endpoint caching can change double-precision summation
order in Schema 4. The benchmark checks logits, normalized policy
probabilities, and values for both viewers separately from path,
root-visit, and selected-plan agreement.

The default benchmark profiles these arms separately. CPU and elapsed
times use rounds without profiling, alternating the arm order. Each
profiled round also records endpoint projections and hits, argument
sparsity, and forward workspace growth.

| Arm | Forward pass | Menu cache |
| --- | --- | --- |
| `ranked64-original` | Shared board across chunks | Off |
| `ranked64-relation` | Adds relation endpoint projections | Off |
| `ranked64-endpoints` | Adds argument endpoint projections | Off |
| `ranked64-semantics` | Adds projected argument semantic bundles | Off |
| `ranked64` | Adds direct sparse argument emission and projection | Off |
| `ranked64-original-cache` | Shared board across chunks | On |
| `ranked64-cache` | All inference changes | On |

Use the replay from the first command for white–red priority, and add
`--combat --turn 38` for the wide combat root. The recorded
`blue-green-actions.jsonl` and `white-black-actions.jsonl` in
`Cards/artifacts/inference-search-build` cover turns 8/15 and 10/27,
respectively. Keep the 128-trajectory budget and use a distinct output
file for every invocation.

### Results on the nine archived roots

Each arm used 128 trajectories, four worlds, depth 16, and the same
width-32 checkpoint, ranked menus, seeds, and recorded positions.
Values are median process CPU milliseconds from three uninstrumented
rounds. The development machine was also collecting a training
generation during this sweep. The paired arms were interleaved within
each round, and short samples were limited by the resolution of the
Windows process CPU counter.

| Root | Original | Relation endpoints | Both endpoints | Argument semantics | Sparse arguments | Original + cache | All changes + cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| White–red T8 | 266 | 234 | 188 | 188 | 172 | 156 | 94 |
| White–red T20 | 1,656 | 1,266 | 1,172 | 1,188 | 938 | 1,000 | 516 |
| White–red T38 priority | 1,984 | 1,047 | 1,203 | 1,141 | 1,188 | 2,125 | 1,188 |
| White–red T38 combat | 2,281 | 1,391 | 1,641 | 1,469 | 1,312 | 2,234 | 1,266 |
| White–red T44 | 2,375 | 1,375 | 1,438 | 1,375 | 1,266 | 2,250 | 1,234 |
| Blue–green T8 | 109 | 78 | 78 | 109 | 78 | 47 | 47 |
| Blue–green T15 | 328 | 312 | 250 | 250 | 250 | 188 | 141 |
| White–black T10 | 125 | 125 | 141 | 109 | 125 | 78 | 47 |
| White–black T27 | 1,188 | 891 | 734 | 750 | 594 | 359 | 234 |

The sum of the nine medians fell from **10.31 to 5.92 CPU seconds**
without the menu cache, and from **8.44 to 4.77 CPU seconds** with it.
With the cache enabled this is 7.32 to 4.14 CPU milliseconds per
trajectory across the corpus. On the uncached T20 root, the projected
argument endpoints were reused 465,399 times after 3,015 initial
projections. Argument projection and tree aggregation fell from
about 1,234 to 703 ms of profiled thread CPU there. At T38 combat,
requirements still took about 1,047 ms and relation pooling 500 ms
in the instrumented optimized run. Use the uninstrumented medians for
overall speed and the separate profile for attribution.

Across the root predictions, the maximum absolute logit and value
differences were both below `1e-15`, and the maximum probability
difference was below `9e-17`. All root atomic policy rankings agreed
on their top action. Sparse arguments alone preserved the complete
trajectory-and-values fingerprint at every root. Across the complete
optimization, trajectories and final plans matched the original at
seven roots and the root visit distribution matched at eight.
The T38 priority and T44 roots produced different plans after
the relation projection changed the addition order. Their winning
aggregate values differed by about `2.2e-16` and `1.5e-16` respectively.
Both arms completed all 128 trajectories. The T38 priority case
used 1,683 and 1,686 simulator advances. Playing strength needs a
game-level comparison.

### Duplicate features and remaining work

The benchmark inspects the full visible atomic menu outside the timed
search. It compares requirement rows by endpoint indices and complete
feature vectors. It compares argument trees by endpoints, semantic
bundle ID, feature vector, and ordered child identities. These are
exact counts for the inspected menus. Argument storage in a search is
bounded by the 32-action chunks.

| Root | Requirements / unique | Arguments / unique complete subtrees | Nonzero argument cells |
| --- | ---: | ---: | ---: |
| White–red T20 | 880 / 766 | 213 / 51 | 2.19% |
| White–red T38 priority | 2,080 / 1,782 | 155 / 96 | 2.24% |
| White–red T44 | 2,324 / 1,990 | 4,114 / 2,563 | 2.63% |
| White–black T27 | 537 / 392 | 184 / 116 | 2.42% |

On the two largest requirement graphs, roughly 14% of rows repeat an
exact input. Deduplication would add a lookup to every row while still
adding every embedding to the pool. Repeated argument subtrees are
more common in several of these menus. A subtree experiment should
measure reuse within actual inference chunks now that the base
projection is sparse. These measurements leave deduplication,
subtree memoization, and low-level numeric changes as separate
experiments. Detailed JSONL files are
`Cards/artifacts/sparse-inference-build/final-*.jsonl`.

The optimized DLL also completed ten tiered training and ten
fixed-budget validation games across the ten matchups with a 12-turn
cap. Collection saved 189 training and 193 validation examples. A
one-epoch fit exported a Schema 4 checkpoint, which passed the
native model test. The larger generation already in progress uses
the DLL recorded at its launch. The
[training commands](TRAINING_COMMANDS.md) cover starting a run with
the optimized DLL and an existing checkpoint.

## Detailed kernel and subtree profiling

Build the evaluation DLL from the [evaluation commands](TRAINING_COMMANDS.md),
then run the same archived positions with `--profile-inference
--detailed-profile --modes ranked64 ranked64-cache`. The timing rounds
still run without instrumentation. The final profiled round samples
sparse requirement projection, endpoint accumulation, requirement
activation, and the argument tree matrix projection once every 67 rows.
It also runs an empty timing scope to help interpret short wall intervals.
Per-operator CPU samples are coarse on Windows. The direct Float32
activation comparison uses the sampled pre-activation inputs and records
absolute error relative to Double. Search continues to use Double.

The same profiled round interns complete argument subtree inputs during
the actual policy forward passes. It counts duplicate identities
within a chunk and across chunks of one board, with request and turn
breakdowns. Duplicates are measured for nodes that reached inference.
The menu-cache arm can skip whole policy calls before this profiling
point. Requirement feature identity counts exclude the endpoints.
The graph counters retain the existing producer–consumer model and
measure visible cards, scanned ability instances, links, matched entity
pairs, assessment reuse, and inactive or unsatisfied rows by mechanic.

On the nine cached searches, the audited policy calls processed
241,494 argument nodes with 43,208 distinct board-local identities.
About 75% of all occurrences already repeated within their own
32-action chunk. The same searches projected 2,923,944 requirement
rows representing 221,485 distinct feature vectors summed per board.
Feature-only reuse therefore has more potential hits than reusing
complete endpoint-and-feature rows, but owns a smaller part of the
cost left after endpoint reuse.

| Cached root | Argument nodes / distinct subtrees | Requirement rows / distinct feature vectors | Mean visible cards / links per board |
| --- | ---: | ---: | ---: |
| White–red T8 | 6,509 / 3,024 | 46,999 / 16,398 | 19.4 / 18.1 |
| White–red T20 | 83,577 / 16,916 | 246,971 / 30,024 | 36.0 / 62.0 |
| White–red T38 combat | 21,729 / 741 | 874,352 / 49,432 | 59.7 / 142.3 |
| White–red T44 | 67,504 / 15,282 | 863,316 / 42,216 | 67.9 / 160.7 |
| White–black T27 | 36,781 / 2,193 | 93,301 / 18,281 | 39.9 / 33.7 |

Card-moved links accounted for 665,056 of the 874,352 requirement
rows on the wide combat root, and 646,680 of 863,316 at T44. The
encoder still emits trees for inactive links, giving the model their
status and requirement features. The measurements alone don't establish
which of those rows the model needs for strength.

The average sampled wall interval was 1,089 ns for sparse feature
projection, 972 ns for endpoint addition, 1,253 ns for Double
activation, and 1,457 ns for the argument tree matrix. The empty
scope averaged 910 ns. These short sampled intervals are directional.
The same real activation inputs averaged 1,264 ns for Float32
`tanh`, excluding conversion. All sampled absolute inputs were below
1, the largest observed Float32 activation error was about
`6.1e-8`, and the tested Float32 activation offered no consistent
timing gain. The comparison covers the activation kernel only.

### Argument subtree cache experiment

`--modes ranked64-cache ranked64-subtree-cache` compares the same
ranked and menu-cached search with and without a board-local subtree
cache. It stores completed embeddings for identities that include the
sparse features, endpoints, bundle, and ordered child identities.
It adds the cached embedding once for each occurrence in the original
order. The experiment retains at most 4,096 completed embeddings per
board and keeps the mode opt-in.

| Root | Baseline CPU ms | With subtree cache CPU ms | Hits |
| --- | ---: | ---: | ---: |
| White–red T8 | 94 | 94 | 3,485 |
| White–red T20 | 422 | 391 | 66,661 |
| White–red T38 priority | 984 | 922 | 16,764 |
| White–red T38 combat | 1,172 | 1,281 | 20,988 |
| White–red T44 | 1,172 | 1,141 | 52,222 |
| Blue–green T8 | 47 | 31 | 299 |
| Blue–green T15 | 94 | 94 | 2,245 |
| White–black T10 | 47 | 31 | 1,034 |
| White–black T27 | 234 | 234 | 34,588 |

Across three timed rounds and all nine roots, the CPU-median sum was
4.27 s versus 4.22 s. Search and value fingerprints matched in every
pair. The 198,286 hits saved the same number of feature projections,
tree matrix projections, and activation rows. They also added cache-key
construction, lookup, and embedding storage. The total stored embedding
payload over the nine profiled searches was 10.55 MiB, summed across
boards. This excludes metadata and is separate from peak residency.
The small aggregate gain and the slower wide combat root favor keeping
the current default. Detailed results are under
`Cards/artifacts/learning-evaluation-build/subtree-*.jsonl`.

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
