# Contextual Schema 5 experiment checklist

Use the running pilot's configuration as the experimental baseline: Schema 5,
width 32, relation and entity-group mean pooling, pooled stack context, MSE value,
and bounded neural PUCT with menu caching. Keep its original DLL, dataset,
settings and checkpoints together. Record all changes in separate runs.

## P0 · Complete the pilot and find the tactical regressions

- [ ] **Finish the existing run.** Collect 1,000 training and 50 validation games,
  fit for at most eight epochs with patience two, and finish the paired arena
  against the initial model. Archive the checkpoint, training metrics, game
  logs and manifest. Use the same command if the run needs to resume.
  [Pilot command](MCTS_STACK_CONTEXT.md#commands)
- [ ] **Audit collection and missing value targets.** Group by split, deck
  matchup and game stage. Use turns 1–10, 11–25 and 26+ as the initial stage
  bins. Count wins, genuine draws, each type of cap, unique games with value
  supervision, and policy-weighted, value-weighted, value-only and masked
  positions. Compute value coverage as value-weighted rows divided by all
  saved rows. Report CPU and wall time, median, mean, p90, p99, and neural and
  material fallback counts. Separate measured collection wall time from
  accumulated time across workers.
- [ ] **Replay representative capped seeds.** Take capped games and finished
  controls from the same matchups. Log late-game passes, attacks, blocks,
  remaining resources and movement toward a terminal state. If caps remove much
  of the late-game supervision, compare longer turn limits or selective
  extensions on matched seeds and report additional terminal outcomes per
  CPU-hour. Test a stronger initial teacher separately.
- [ ] **Report each epoch.** Record policy cross-entropy, KL, top-1 and top-3,
  value MSE, Brier score, calibration and prediction variance. Add gradient
  norms, relative parameter updates, state and action saturation and effective
  rank where available. Mark missing measurements in the archived run.
- [ ] **Evaluate the selected checkpoint against fixed opponents.** Use mirrored
  seats, independent seeds and the same budgets. Start with Modular, material
  UCT and heuristic PUCT with material leaves. Include the initial random
  checkpoint, the previous normalized Schema 5 and a strong UCT-distilled
  checkpoint. Report the paired score and interval, completed pairs, caps by
  matchup and search cost. Use policy-only for comparisons between learned models.
- [ ] **Reproduce the tactical regressions from archived checkpoints.** Start
  with the saved 24/128/256 results. Classify each fixture and seed as preserved,
  improved, regressed or unresolved relative to direct policy. Add a search-only
  evaluator that loads the exact frozen checkpoints for 64/512/1,024; keep worlds,
  depth, seeds and candidate settings matched. Keep the 28 training roots and
  distinct holdout results separate.
- [ ] **Explain the reproducible regressions.** For each root action record legal
  and admitted status, initial logit and prior, visits, mean and variance of Q,
  terminal outcomes, leaf evaluator counts, depth and values, and the final
  selection score. Compare direct policy, UCT and PUCT with material and learned
  leaves, using uniform and learned priors for the relevant PUCT arms. Check
  candidate exclusion and composite-action choices before attributing failures
  to the value head. The existing fixture runner provides the first ablations.
  [Tactical benchmark](MCTS_TACTICAL_LEARNABILITY.md)

## P1 · Generalize and scale in separate experiments

- [ ] **Tune search on a development split.** Sweep prior temperature
  (0.5/1/1.5/2/4) and exploration strength one at a time. Compare policy-only,
  24/128/256/512 trajectories, and 12/50/100 ms. For timed runs record completed
  trajectories, encoding and inference time, total time and deadline overshoot.
- [ ] **Train on local tactical continuations.** Compare roots only, roots plus
  immediate successors, and roots plus a bounded deeper neighborhood. Label
  descendants independently in the correct perspective. Match update counts
  and record CPU cost. Repeat the budget sweep on the same fixtures.
- [ ] **Build the first 100–300 parameterized roots.** Start with stack and combat,
  then add removal, resources and synergies. Keep related roots and descendants
  together, audit duplicate encodings, and reserve a final test split. Measure
  unseen parameter combinations and ranges first, then unseen cards, mechanics,
  tactical families and decks.
- [ ] **Match value training to real leaf usage.** Compare sampled leaf types,
  phases, perspectives, depth and board complexity with saved positions. Add
  bounded samples of missing on-policy states where that comparison justifies it.
  Encode each player's perspective using only the information that player can observe.
- [ ] **Ablate training changes on frozen games.** Compare shard widths 1/4/8 and
  add 16 after extending the current CLI. Match update counts and sample exposure.
  Record unique games and matchups per batch, memory and fit time. Track
  per-layer saturation and gradient alignment. Evaluate transition weights
  0/0.10/0.25/0.50 as a separate experiment.
- [ ] **Extend the learning curve.** Archive and evaluate at 2,500, 5,000 and
  10,000 unique training games before committing to larger runs. Compare
  random self-play, teacher distillation and tactical pretraining at matched
  experience and report CPU cost. Use the same opponents throughout.

## P2 · Verify stack boundaries before expanding the encoder

- [ ] Test multi-target and extra bindings, stale references and zone re-entry,
  triggered and activated abilities, equivalent spells, stack order and hidden
  information. Keep the original and explicit-argument variants as controls.
  Extend contextual relations or hidden width only after a fixture or held-out
  run demonstrates a concrete limitation.

## Run and inspect

Run from the repository root in PowerShell.

```powershell
$python = ".venv/Scripts/python.exe"
$build = "Cards/artifacts/stack-context-build"
$pilot = "$build/full-game-pilot"
$library = "$build/Release/cards_priority.dll"
$suite = "Cards/benchmark_suite/training_data"

Get-Content "$build/full-game-pilot.log" -Tail 10
Get-Content "$pilot/state.json" -Raw | ConvertFrom-Json

# After collection, fitting and the paired arena are archived
& $python -B "$suite/learning_curve.py" --run $pilot --library $library `
    --output "$build/pilot-summary" --summary-only

# Equal-work and equal-time matches against fixed and previous neural checkpoints
& $python -B "$suite/learning_curve.py" --run $pilot --library $library `
    --output "$build/pilot-budget-arena" --milestones 1000 `
    --budgets policy 24 128 256 512 12ms 50ms 100ms --pairs-per-matchup 10 --jobs 2
```

The learning-curve command compares neural checkpoints. Use the separate
opponent arena for the Modular and material search comparisons. The
[training commands](TRAINING_COMMANDS.md) describe model provenance and
arena settings.
