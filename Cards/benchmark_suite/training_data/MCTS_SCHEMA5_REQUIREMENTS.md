# Schema 5 factorized board requirements

The first Schema 5 experiment changes how the board encoder represents
requirements of interacting abilities. The entity rows, printed semantic
bundles, base mechanic links, action argument trees, deck profiles,
opponent features and belief inputs use the established tactical encoder.
Schema 4 remains available for comparison.

The [replication and head ablations](MCTS_SCHEMA5_VALIDATION.md)
measure how the pilot result changes across initialization seeds
and exported epochs.

## What the factorized graph represents

The generated catalog provides the static requirement templates.
The encoder assesses a template for a visible card binding and its
controller once. The existing Schema 4 action encoder still uses each
producer–consumer link and its paired check.

For board inference, Schema 5 emits one requirement tree per relevant
runtime ability binding, event, role and selected template. A
producer event guard can select a different template from the
ability's ordinary condition. A producer and a consumer each have
their own assessment. Their rows point to their own visible entity.
The root summarizes distinct compatible counterpart cards in active,
preparable and inactive connections. The encoder derives that set
using the existing compatibility checks. Individual bindings retain
their own availability and satisfaction values.

For example, one ability that produces a card-moved event may match
several triggers. Schema 5 emits its producer requirement tree once
and emits each trigger's own consumer requirement tree. The
producer's root records how many compatible counterparts are active,
preparable or inactive. Each trigger's condition still carries
the status assessed for its own card and controller.

The first experiment retains the exact explicit compatibility graph.
The savings come from emitting fewer requirement trees per graph.
The full mechanic-channel design, contextual embedding pools and
reusable action plans are later architecture experiments.

The experiments reuse the tactical network's tensor sizes, optimizer,
policy and value heads, and transition head. Portable Schema 5 models
have the `CARDPV07` header and report Schema 5 to callers. Fitted
optimizer checkpoints carry a separate schema marker. The trainer
checks that marker on warm-start, and replay checks dataset schema.
The shape compatibility allows a same-weight cost benchmark while
keeping independently fitted policies separate.

## Fixed-position cost

The nine archived roots use 128 trajectories, four sampled worlds,
depth 16, ranked candidate generation and the exact-path menu cache.
Both arms load the same width-32 parameter bytes. A different
observation graph can change MCTS choices even at the same weights.
CPU figures are medians of three uninstrumented searches in
alternating order.

| Root | Visible requirement rows, Schema 4 → 5 | Search CPU, Schema 4 → 5 |
| --- | ---: | ---: |
| White–red T8 | 231 → 152 | 78 → 62 ms |
| White–red T20 | 880 → 412 | 297 → 297 ms |
| White–red T38 priority | 2,080 → 732 | 625 → 391 ms |
| White–red T38 combat | 2,080 → 732 | 1,094 → 625 ms |
| White–red T44 | 2,324 → 806 | 734 → 484 ms |
| Blue–green T8 | 43 → 35 | 31 → 16 ms |
| Blue–green T15 | 72 → 53 | 94 → 109 ms |
| White–black T10 | 82 → 58 | 31 → 31 ms |
| White–black T27 | 537 → 244 | 156 → 125 ms |

Across the nine searches, requirement rows fell from 2,923,944 to
1,013,922 and the sum of CPU medians fell from 3.14 to 2.14 seconds.
The search arms completed the same number of trajectories, with
15,669 and 15,946 simulator advances, respectively. Their selected
plans matched at five roots. These timing results describe the
representation change with identical parameter bytes. Strength
requires fitted checkpoints and paired games.

The Schema 4 search fingerprints matched the archived baseline at
all nine roots. At every root the two native training exports matched
exactly for global state, entities, actions, arguments and all
nonrequirement relations. At six roots a swap between a concealed
opponent hand card and a library card left the entire Schema 5
actor export identical. Moving the changed card to a public
graveyard changed the export in every positive control. The other
three roots lacked a suitable concealed pair.

## Reproduce the cost experiment

From the repository root in PowerShell, build once in a new directory.

```powershell
$build = 'Cards/artifacts/schema5-build'
$archive = 'Cards/artifacts/request-search-build'
$library = "$build/Release/cards_priority.dll"
$baseline = "$archive/archived-validation-model.pv"
$factorized = "$build/schema5-matched-weights.pv"
$python = '.venv/Scripts/python.exe'
cmake -S . -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority_test --parallel 3 -- /nodeReuse:false
ctest --test-dir $build -C Release -R '^cards_priority_test$' --output-on-failure
& $python -B -c "from pathlib import Path; import sys; a,b=map(Path,sys.argv[1:]); payload=a.read_bytes(); assert payload[:8]==b'CARDPV06'; b.write_bytes(b'CARDPV07'+payload[8:])" $baseline $factorized
& $python -B Cards/benchmark_suite/training_data/benchmark_candidate_search.py `
    --library $library --model $baseline --factorized-model $factorized `
    --actions "$archive/white-red-133030006-actions.jsonl" --turn 8 20 38 44 `
    --profile-inference --modes ranked64-cache --iterations 128 --repeats 3 `
    --output "$build/factorized-white-red.jsonl"
```

For the other roots, use `--combat --turn 38` on white–red and
the blue–green and white–black replays described in the
[neural inference report](MCTS_NEURAL_INFERENCE.md). The benchmark
validates the matched model bytes and the existing export invariants
before reporting each root. The recorded sweep is under
`Cards/artifacts/schema5-build/final-*.jsonl`.

## Independently fitted comparison

The comparison command collects both representations from one
frozen Schema 4 teacher with the same seeds and search settings.
It verifies that every saved target and other nonrelation data
matches, apart from CPU and wall time. It then fits two width-32
models from the same random initialization and records collection,
fit, and arena work separately. A red holdout excludes red matchups
from both students' optimizer updates. Red validation games select
the exported epoch. The paired arenas then use fresh seeds. The
teacher already trained on the full set of deck pairings.

```powershell
$sourceRun = 'Cards/benchmark_suite/training_data/runs/sparse-neural-cycle-20261212'
$teacher = (Get-Content -Raw "$sourceRun/state.json" | ConvertFrom-Json).best.model
& $python -B Cards/benchmark_suite/training_data/run_schema_comparison.py `
    --library $library --teacher $teacher --output "$build/red-holdout" `
    --holdout-deck red --games-per-matchup 10 --validation-games 5 `
    --epochs 2 --jobs 4 --turn-limit 50 --pairs-per-matchup 5 --budgets 24 50ms
```

The fixed-trajectory and timed arenas use the same paired seeds.
Training at equal CPU cost and comparisons on unseen card pools
need separate dataset splits or compute budgets.

The initial integration check collected ten training games and ten
validation games per schema with a 12-turn cap. All 187 training
and 199 validation positions matched on the retained targets and
other feature tables. Requirement rows fell from 46,259 to 26,726
across the saved samples. Both models completed a fit epoch and
exported native checkpoints. The separate native/Python checks
compared 40 live positions per schema across two deck pairings
and both open and closed deck-list modes. The maximum absolute
error for Schema 5 was `6.66e-16`.

### Red-holdout pilot result

The pilot finished 60 training games and 20 red validation games per
schema. It retained 1,330 training positions and 535 validation
positions in each arm. The paired verifier matched every feature row
outside the live requirements and matched all training targets.
The saved requirement rows fell from 244,666 to 144,143. Both models
trained for two epochs from the same initialization. Validation
selected epoch two for Schema 4 and epoch one for Schema 5.

| Arena | Schema 5 wins | Schema 4 wins | Schema 5 paired score | 95% paired bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| 24 trajectories | 33 | 7 | 82.5% | 72.5–92.5% |
| 50 ms cooperative deadline | 38 | 2 | 95.0% | 87.5–100.0% |

Both arenas completed all 20 seed pairs. At 50 ms, outside opening
searches Schema 5 averaged 138.9 trajectories per search and Schema 4
averaged 130.0. Schema 5 also won at the fixed 24-trajectory budget.
The two-epoch fit used 116.66 CPU seconds for Schema 4 and 105.56
for Schema 5. Their selected validation policy cross-entropies were
1.1631 and 1.1632, and their value MSEs were 1.0074 and 1.2040.
The arena result came from one initialization seed and four red
matchups within the current catalog. It measures the two exported
checkpoints under those conditions. The raw comparison is in
`Cards/artifacts/schema5-build/red-holdout/summary.json`.
