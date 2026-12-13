# Native training commands and game timing

Run these examples from the repository root in PowerShell. Use a fresh
output folder when changing generation options. The collector resumes
an interrupted, identical command from completed shards.

The [neural stabilization experiments](MCTS_NEURAL_STABILIZATION.md) describe
the optional relation and entity-group pooling settings and their paired
benchmarks.

The [stack-context benchmark and pilot](MCTS_STACK_CONTEXT.md) show how to
train the contextual Schema 5 encoder with mixed-shard batches, value-only
positions, and masked terminal targets for capped games.

[Generation commands](MCTS_GENERATION_COMMANDS.md) continue that pilot with
its optimizer state and replay data, and benchmark each trained candidate
against its predecessor.

The [fitting guide](MCTS_FITTING_PROFILE.md) covers the combined NumPy
kernels, lossless dictionary shards, and the Generation 3 warm start.

## Build and choose the starting checkpoint

```powershell
cmake -S . -B Cards/artifacts/request-search-build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build Cards/artifacts/request-search-build --config Release --target cards_priority --parallel 4 -- /nodeReuse:false
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$runs = 'Cards/benchmark_suite/training_data/runs'
$base = "$runs/capped-transition-50t-1000-20261211/model"
$library = 'Cards/artifacts/request-search-build/Release/cards_priority.dll'
$run = "$runs/request-tiers-pilot"
New-Item -ItemType Directory -Force $run | Out-Null
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUNBUFFERED = '1'
```

## Generate data and fit

```powershell
& $python -B $train collect --output "$run/data" --library "$library" `
    --teacher puct-final-bounded --teacher-model "$base/agent.pv" `
    --schema 4 --opponent-features --open-lists --transition-worlds 4 `
    --games-per-matchup 90 --validation-games 10 --seed 180030000 --shard-size 2 --jobs 6 `
    --iterations 256 --depth 12 --worlds 4 --tiered-budgets `
    --root-noise 0.2 --root-concentration 6 --move-temperature 1 --temperature-turns 6 `
    --turn-limit 50 --decision-limit 1200 --cutoff-value -0.05 --game-timings `
    2>&1 | Tee-Object -FilePath "$run/collection.log" -Append
if ($LASTEXITCODE -ne 0) { throw 'Collection failed.' }

& $python -B $train train --library "$library" --data "$run/data" `
    --checkpoint "$run/model/checkpoint.npz" --model "$run/model/agent.pv" `
    --warm-start "$base/checkpoint.npz" --hidden 32 --batch-size 48 --learning-rate 0.001 `
    --epochs 20 --patience 2 --min-delta 0.001 --transition-weight 0.25 `
    2>&1 | Tee-Object -FilePath "$run/fit.log" -Append
if ($LASTEXITCODE -ne 0) { throw 'Fitting failed.' }
```

| What to vary | Parameters |
| --- | --- |
| Candidate-generation experiment | Switch between `--teacher puct-final-bounded` and `--teacher puct-final-neural` while keeping the budget fixed. |
| Fixed search baseline | Omit `--tiered-budgets` and set `--iterations 24`, `64`, `128`, or `256`. Keep depth and worlds constant when comparing iterations. |
| Tiered search | Use `--tiered-budgets --iterations 256` with 1–8 worlds. The 256 ceiling also sets the fixed validation budget. |
| Ranked menu cache | Add `--cache-menus` with the schema-4 `puct-final-bounded` teacher. It applies to collection and fixed-budget validation. The dataset manifest records the option for replay and resume. |
| Number of games | With all ten deck pairings, 90/10 games per matchup yields 900 training and 100 validation games. Use 180/20 for 2,000 total or 270/30 for 3,000 total. |
| Validation only | Set `--games-per-matchup 0` and keep `--validation-games` positive. Use the same seed and matchups to replay a previous validation split. |
| Collection benchmark only | Set `--validation-games 0` to collect only the training split, including randomized budgets when enabled. Fitting still needs held-out validation examples. |
| Unseen deck evaluation | Use `--holdout-deck red` when you specifically want to reserve every red matchup for validation. |
| Collection checkpointing | `--shard-size 1` saves each game as it finishes. `--max-shards 10` pauses after ten new shards so you can test or resume later. |
| Game limits | `--turn-limit` and `--decision-limit` set game bounds. `--cutoff-value -0.05` keeps capped games with that value target on both seats. Omitting it retries those games. |
| Fit stopping | `--epochs` is a ceiling. `--patience 2 --min-delta 0.001` allows two stale validation epochs. The export uses the trained epoch with the lowest policy cross-entropy plus value MSE. |

Tiered search draws the full budget on one quarter of eligible searched
training decisions. Cheap searches use no exploration noise or temperature
sampling and keep value and transition supervision. Full searches also
supply policy targets. The native loop skips singleton requests. Mana-only
menus get 8/32, move-choice requests 16/64, reactions and blocks 24/128,
and main-phase priority and attackers 48/256. Move-choice requests can
come from spell effects as well as costs. Validation uses the fixed
declared trajectory count and plays without root exploration.

The bounded teacher builds complete payment and combat plans with the
ranked native generators. The [request architecture audit](MCTS_REQUEST_AUDIT.md)
describes the request boundaries and remaining persistence work.

## Read the logs

Run these commands from a second PowerShell window using the same `$run`
path:

```powershell
Get-Content "$run/collection.log" -Tail 10 -Wait
Get-Content "$run/fit.log" -Tail 5 -Wait
```

With `--game-timings`, each finished shard prints mean and longest
game-attempt wall time, plus the seed and stopping turn of the longest
attempt. A game still running inside a shard appears when that shard
finishes. Use a single game per shard to see results as soon as each game
ends. The final JSON has mean, median, 90th and 99th percentiles, and
maximum CPU and wall time for each split and matchup. It also reports
the longest seed, turn, and termination status for each clock:

```powershell
$report = Get-Content "$run/data/collection.json" -Raw | ConvertFrom-Json
$report.train | Select-Object cpu_per_game, wall_per_game, outcomes
$report.validation | Select-Object cpu_per_game, wall_per_game, outcomes
$fit = Get-Content "$run/model/checkpoint.metrics.json" -Raw | ConvertFrom-Json
$fit.epochs | Select-Object epoch, policy_cross_entropy, value_mse
```

Game wall time is elapsed time inside the worker, including contention.
Worker CPU time measures work charged to the process. The report includes
turn-cap and decision-cap results and any earlier attempts that were
retried. Summed worker durations differ from end-to-end elapsed time when
games run in parallel. The 50-turn cap bounds game steps. A single
expensive search or a busy late-game board can still take time.

## Run a generation with an arena

`learn_native.py` runs collection, fitting, and the promotion arena in
sequence. For example, use the same common variables as above and a
fresh output folder:

```powershell
& $python -B Cards/tools/learn_native.py --library "$library" --output "$runs/request-tiers-generation" `
    --initial-model "$base/agent.pv" --initial-checkpoint "$base/checkpoint.npz" `
    --schema 4 --opponent-features --open-lists --teacher puct-final-bounded `
    --teacher-iterations 256 --depth 12 --worlds 4 --tiered-budgets --game-timings `
    --games 90 --validation-games 10 --shard-size 2 --jobs 6 --generations 1 `
    --turn-limit 50 --decision-limit 1200 --cutoff-value -0.05 `
    --transition-worlds 4 --transition-weight 0.25 --hidden 32 --epochs 20 --patience 2 --min-delta 0.001 `
    --arena-iterations 24 --pairs 10 --min-pairs 40
```

Each generation mirrors collection, fitting and arena output to the console
and `<output>/generation-NNN/generation.log`. The UTF-8 log includes warnings,
game timing summaries from `--game-timings`, and epoch metrics. Resuming
appends to the same log.
The arena compares candidate and incumbent under the common final-leaf
search budget. Its games and paired score are saved under the generation.

## Cached iterative collection

The following configuration starts from the fitted 900-game checkpoint.
It collects 1,000 training games and 20 fixed-budget validation games
per generation. The first generation pauses after archiving its model
and arena results. The latest candidate supplies the next generation's
self-play data. Promotion uses the paired arena and the fixed starting
reference. Both arena seats use ranked bounded search with the cache.
Validation holds out game seeds within the same ten deck pairings.

```powershell
$library = 'Cards/artifacts/inference-search-build/Release/cards_priority.dll'
$run = "$runs/cached-neural-cycle-20261212"
New-Item -ItemType Directory -Force $run | Out-Null
& $python -B Cards/tools/learn_native.py --library $library --output $run `
    --initial-model "$base/agent.pv" --initial-checkpoint "$base/checkpoint.npz" `
    --arena-reference-model "$base/agent.pv" --latest-self-play `
    --schema 4 --opponent-features --open-lists --teacher puct-final-bounded `
    --teacher-iterations 256 --depth 12 --worlds 4 --tiered-budgets --cache-menus --game-timings `
    --games 100 --validation-games 2 --shard-size 2 --jobs 6 --generations 5 --pause-after-generation 1 `
    --seed 192030000 --turn-limit 50 --decision-limit 1200 --cutoff-value -0.05 `
    --root-noise 0.2 --root-concentration 6 --move-temperature 1 --temperature-turns 6 `
    --transition-worlds 4 --transition-weight 0.25 --hidden 32 --epochs 20 --patience 2 --min-delta 0.001 `
    --replay-generations 2 --replay-capacity 200000 --arena-iterations 128 --arena-clock-ms 12 --pairs 10 --min-pairs 40 `
    2>&1 | Tee-Object -FilePath "$run/learning.log" -Append
```

Follow `learning.log` during collection and read `generation-001/data/collection.json`
for final split timings. Resume by retaining the model, library, and
run settings and moving the pause to the next generation.
The [neural inference audit](MCTS_NEURAL_INFERENCE.md) documents the
fixed-position performance and correctness checks.

```powershell
& $python -B Cards/benchmark_suite/training_data/audit.py `
    --data "$run/generation-001/data" --output "$run/generation-001/data-audit"
```

Run the audit after both splits have finished to inspect late-game
coverage, training masks, and graph size in the retained examples.

## Train with the faster Schema 4 forward pass

Build the new DLL into its own directory. Use a fresh run directory and
seed stream with the cached iterative command above. Each run records
the exact library digest. The width, tiered search settings, model format,
game limits, and logging flags in that command apply here as well.

```powershell
$build = 'Cards/artifacts/sparse-inference-build'
cmake -S . -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority --parallel 3 -- /nodeReuse:false
$library = "$build/Release/cards_priority.dll"
$run = "$runs/sparse-neural-cycle-20261212"
```

In the launch command, use these values for `$library` and `$run`.
Set `--seed 220030000 --validation-games 5` for 50 held-out games across
the ten matchups. To warm-start from a later generation, point
`--initial-model` and `--initial-checkpoint` at that generation's model
and optimizer checkpoint. Keep the original `--arena-reference-model`
when comparing generations against the same starting reference.

## Measure playing strength across generations

The learning-curve tool reads completed generations from their run
manifests. Pass multiple runs in teacher-chain order when a run started
from the final candidate of a previous run. It records selected-epoch
metrics and collection CPU hours, and evaluates the checkpoint that
first crosses each specified training-game milestone. It uses the same
seed stream and swaps seats in every pair. The fixed reference and the
previous-generation candidate have separate result curves.
Pass only the earlier run until the next run has created its manifest.
The evaluation uses the latest named run's deck visibility by default.

```powershell
$arenaBuild = 'Cards/artifacts/learning-evaluation-build'
cmake -S . -B $arenaBuild -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $arenaBuild --config Release --target cards_priority --parallel 3 -- /nodeReuse:false
& $python -B Cards/benchmark_suite/training_data/learning_curve.py `
    --run "$runs/cached-neural-cycle-20261212" --run "$runs/sparse-neural-cycle-20261212" `
    --library "$arenaBuild/Release/cards_priority.dll" `
    --output "$arenaBuild/learning-curve" --jobs 2 --pairs-per-matchup 10 `
    --milestones 1000 5000 10000 25000 50000 100000 `
    --budgets policy 24 128 256 12ms 50ms 100ms
```

Use `--summary-only` for archived fit metrics and collection cost
without running more games. For a deck-specific slice, add
`--deck red` with a distinct output directory. The report indicates
whether that deck appeared in the current training split. A true
held-out evaluation requires excluding it throughout the teacher chain.

Policy-only play scores the visible atomic menu without search or a
learned value decision. It keeps the opening hand and records a
heuristic fallback when the native model cannot encode a menu. Search
arms use identical settings on both seats. Timed runs report actual
trajectories, search wall time, and deadline overshoot per agent. Opening
searches are counted separately for overshoot because they use their
own fixed opening budget. The deadline is cooperative, so move generation,
sampling, or a full trajectory can finish after it. Use the paired
interval and completion count when interpreting each point.

The [Schema 5 experiment](MCTS_SCHEMA5_REQUIREMENTS.md) includes a
paired collection and training command for comparing the two requirement
representations on one frozen teacher's games.

The learning curve counts distinct collection manifests from the runs
you pass. Replay games and the number of examples available and selected
for each fit are reported separately. Use `--initial-training-games`
when the first imported checkpoint has a verified game count.
Use `--lightweight-budgets policy 24` to evaluate every generation
at those budgets while reserving `--budgets` for the specified milestones.
The [Schema 5 validation commands](MCTS_SCHEMA5_VALIDATION.md) cover
initialization replicates, separate test decks and individual head ablations.
