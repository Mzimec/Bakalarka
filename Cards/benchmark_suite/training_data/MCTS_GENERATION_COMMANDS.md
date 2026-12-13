# Contextual Schema 5 generation commands

## Continue from Generation 1

Run from the repository root in PowerShell. Use the finished pilot's candidate,
optimizer checkpoint and pinned native DLL. The pilot's deployment gate
retained the initial model. The candidate record under `generations` identifies
the trained model and weights selected at epoch 8.

```powershell
$python = ".venv/Scripts/python.exe"
$suite = "Cards/benchmark_suite/training_data"
$build = "Cards/artifacts/stack-context-build"
$pilot = "$build/full-game-pilot"
$pilotState = Get-Content "$pilot/state.json" -Raw | ConvertFrom-Json
$g1 = $pilotState.generations[0]
$library = $pilotState.options.library
$run = "$build/contextual-schema5-g2-g5"

& $python -B Cards/tools/learn_native.py `
    --initial-model $g1.candidate.model --initial-checkpoint $g1.candidate.weights `
    --initial-training-games 1000 --replay-data $g1.dataset --replay-generations 2 `
    --library $library --output $run --seed 84000000 `
    --schema 5 --stack-context entity-mean --relation-pooling mean --mean-entity-groups `
    --hidden 32 --value-objective mse --teacher puct-final-bounded --cache-menus `
    --latest-self-play --games 100 --validation-games 20 --generations 4 --pause-after-generation 1 `
    --teacher-iterations 256 --worlds 4 --depth 12 --tiered-budgets --validation-tiered-budgets `
    --epochs 20 --patience 4 --min-delta 0.001 --mix-shards 4 `
    --value-only-per-seat 4 --turn-limit 50 --decision-limit 8000 --mask-cutoffs `
    --shard-size 10 --jobs 6 --game-timings --arena-iterations 128 --pairs 10 --min-pairs 40 `
    2>&1 | Tee-Object -FilePath "$build/contextual-schema5-g2-g5.log" -Append
```

| Parameters | Behavior |
|---|---|
| `--games 100 --validation-games 20` | Counts per matchup. The ten matchups give 1,000 new training games and 200 validation games per generation. |
| `--generations 4 --pause-after-generation 1` | Plans G2–G5 and stops this invocation after G2. G2 is local `generation-001`. Remove the pause or advance it to resume the same run. |
| `--initial-model`, `--initial-checkpoint` | The first supplies inference weights for self-play. The second restores the NumPy optimizer state. Startup checks that they match. |
| `--replay-data`, `--replay-generations 2` | Include the two most recent compatible datasets available. G2 starts with the G1 training shards. Validation shards stay in the original run. More imported datasets can be listed oldest first. |
| `--initial-training-games 1000`, `--seed 84000000` | Records the known experience before G2. Collection uses fresh seeds and increments the base by 22 million each local generation. Replay is reported separately from newly generated games. |
| `--teacher-iterations 256`, both tiered flags | Sets the ceiling and enables request-dependent fast/full budgets in both splits. Cheap searches can supply value targets. Policy metrics use eligible full-search positions. The G1 validation archive remains fixed-budget. |
| `--epochs 20 --patience 4 --min-delta 0.001` | Up to 20 epochs. Stop after four epochs without a qualifying validation improvement. Save the epoch with the lowest validation loss. |
| `--value-only-per-seat 4 --mask-cutoffs` | Adds bounded value-only samples. An unknown terminal target contributes no value loss or calibration result. |
| `--jobs 6 --shard-size 10 --game-timings` | Uses six workers, saves each ten-game training shard, and logs per-game timing summaries. Identical settings resume from existing shards. |
| `--latest-self-play`, arena settings | The latest trained candidate supplies the next generation's data. The promotion gate still decides deployment separately. The command uses a 100-pair screening arena at 128 trajectories and the default 95% completion threshold. |

Use the same output directory and settings to resume. Use a fresh directory
for changes to search, data, training, or promotion settings. Worker count and
pause controls can change when resuming. `--min-completion-rate` sets the
promotion threshold for a new run. Keep the 0.95 default for continuity.

## Repeated benchmark against the predecessor

```powershell
$localGeneration = 1  # G2 is 1, G3 is 2 in this run
$evaluationSeed = 3400400000
& $python -B "$suite/benchmark_generations.py" run --run $run `
    --generation $localGeneration --output "$build/arena-local-$localGeneration-$evaluationSeed" `
    --budgets policy 128 --pairs-per-matchup 10 --depth 12 --worlds 4 --jobs 4 --seed $evaluationSeed
```

The wrapper selects the previous trained candidate from the manifest, or the
imported model for the first local generation. It uses mirrored seats and the
same decks, worlds, depth, candidate settings and seed stream for both models.
Each budget writes `games.jsonl` and `summary.json`. The top-level
`comparison.json` includes the paired interval, completed pairs, caps, and
results by the candidate's deck and the opposing deck. It also reports an
all-game score interval that assigns the unresolved games first zero points
and then one point. This is a sensitivity bound, separate from the bootstrap
interval on completed pairs.

- Use `--deck blue` for the four matchups involving blue.
- Use `--baseline-run $pilot --baseline-generation 1` to hold G1 fixed.
- Use `--budgets policy 24 128 256 512 12ms 50ms 100ms --pairs-per-matchup 40`
  for milestone comparisons. Reuse the evaluation seed for matched
  comparisons. Use a new output directory for each invocation.

## What the Generation 1 archive says about blue

| Candidate's position | Wins | Losses | Turn caps | Decisive win rate |
|---|---:|---:|---:|---:|
| Playing blue | 5 | 142 | 13 | 3.40% |
| Playing against blue | 132 | 19 | 9 | 87.42% |
| No blue in the match | 394 | 86 | 0 | 82.08% |

The aggregate blue matchup score pools two very different roles. Aerial
Domination won only **24 of 298 decisive games** across both agents. It was
already weak in the initial teacher's self-play, with 113 wins from 390
finished blue games. Generation 1 made the blue side weaker in this arena.
Its blue wins were 5/147, versus 19/151 when the initial checkpoint played
blue. Blue had 7,509 saved training positions and 7,465 valid value targets,
including 1,532 of 1,558 late-game positions at turn 26 or later. Candidate
neural fallbacks when playing blue were 0.05% for priors and 0.21% for values.
These counts leave room for differences in what blue learns and how it
chooses moves. They provide no evidence of a general shortage of blue value
labels or an encoder fallback large enough on its own to explain the losses.

All 22 caps hit the turn limit. Twelve came from Generation 1 playing blue
against red. The run had **378 of 400 complete pairs** (94.5%). Its **68.65%
paired score** cleared the score threshold, while the completion rate fell
two pairs short of the 95% gate.

The archive records outcomes and search work per game. It cannot identify
which specific attacks, passes or spell timings lost games. This deck has
bounce, protection and tempo cards, including Unsummon, Glint and Sleep,
with no counterspell in the starter list. For a move-level investigation,
start with the committed choices on a known capped blue/red pair and
compare them with a finished control and with the mirrored seat.

The frozen validation probe shows a possible value error. On the 46
blue-side positions at turn 26+, drawn from seven finished games, the
candidate predicted a mean score of **17.2%** and the observed mean was
**41.3%**. The late-blue Brier score improved from 0.2933 to 0.2021, while
blue remained undervalued on these particular late positions. On 102
own-turn blue priority menus that offered both a pass and a spell or
activation, the first choice was pass on 8 menus before training and 13
after training. These counts describe the direct policy on saved
positions. Repeated positions come from the same games, and the archive
does not identify the moves chosen by Generation 1's MCTS.

```powershell
$arenaDir = Get-ChildItem "$pilot/generation-001/arena-*" -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName "summary.json") } |
    Select-Object -First 1
& $python -B "$suite/benchmark_generations.py" audit --games (Join-Path $arenaDir.FullName "games.jsonl")
& $python -B "$suite/benchmark_generations.py" validation --run $pilot --generation 1

$arena = Get-Content $g1.arena -Raw | ConvertFrom-Json
& $python -B Cards/tools/evaluate_native_prior.py --library $library `
    --model $g1.candidate.model --baseline-model $pilotState.options.initial.model `
    --neural-value --final-neural-value --bounded-candidate `
    --candidate-settings 0 0 1 --baseline-candidate-settings 0 0 1 `
    --iterations 128 --worlds 4 --depth 12 --turn-limit 50 --decision-limit 8000 `
    --matchup blue red --pair-index 0 --seed $arena.seed --trace-actions --jobs 1 `
    --output "$build/blue-red-g1-pair-0000-trace"
```

The audit reads the archived games. The trace replays two games and adds each
committed action, seat, turn, phase, available option count and search work
to the JSONL. It gives a starting point for investigating timing and combat
choices before changing the global search depth.
