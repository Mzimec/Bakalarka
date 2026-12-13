# Stack target context and normalized full-game training

The Schema 5 action encoder now has two opt-in ways to tell two copies of a
spell apart by whom they target. The test position contains two Shocks and one
counterspell, with one Shock dealing lethal damage to the acting player. The
old action projection sees the same features for both counterspell targets
and gives them identical logits. The new encoders use the targets already
visible on the stack. The engine verifies each variant by resolving the
stack after countering each of the two targets.

| Mode | What the action scorer receives |
| --- | --- |
| `none` | Original Schema 5 entity and action features |
| `arguments` | Context children on a binding to a spell. Each child links the spell to a visible bound recipient and carries the binding order. |
| `entity-mean` | An action-facing spell embedding with the mean of its existing outgoing stack-target relation embeddings added to the base embedding. |

`entity-mean` reuses relation projections and computes the update once per
board encoding. It currently uses the two primary target edges already
encoded by the board model. `arguments` also handles extra bound targets
and checks the target object's revision. Both paths use entity indices as
references. Only action inputs receive the contextual update, so the value
head can change through joint training and shared weights. The value head
still consumes the original board projection.

Contextual exports use `CARDPV10` with Schema 5 and dual mean pooling.
The NumPy training checkpoint and collection manifest record the context
mode. Old model files remain loadable. Collect, warm start and self-play
accept the context only with compatible feature settings.

## Tactical comparison

Each fit used the same archived 28 roots and 54 independently labeled
successors, width 32, MSE value loss, no transition loss, and matched
batch construction. The old model used seed 71. Each context mode used
seeds 71–73. The old architecture has a policy KL floor of approximately
0.02476 on these labels. All six contextual fits fell below that floor
by update 5,000.

| Encoder | Policy KL at 1,000 updates | Policy KL at 5,000 updates | Direct training roots | Value MSE at 5,000 updates |
| --- | ---: | ---: | ---: | ---: |
| Original, seed 71 | 0.04487 | 0.02567 | 27/28 | 0.01096 |
| Arguments, three seeds | 0.01719–0.02862 | 0.00100–0.00147 | 28/28 each | 0.01058–0.01339 |
| Entity mean, three seeds | 0.0168–0.0191 | 0.00093–0.00230 | 28/28 each | 0.01049–0.01369 |

The original model selected the correct training action in 84/84, 78/84
and 78/84 full-PUCT trials at 24, 128 and 256 trajectories. The contextual
ranges were 81–84/84, 78–81/84 and 75–81/84. The seven distinct archived
holdout roots yielded 3–4 correct direct choices per contextual seed.
Successor-pair accuracy was 20–21/22. The fraction of state activations
with magnitude at least 0.99 was 7.6–12.7% across contextual fits, compared
with 9.0% for the original checkpoint at the same update count.
On the six stack variants, 11.8–28.1% of contextual action activations
cleared the same threshold, compared with 33.3% in the original model.
The pooled target message had mean L2 norm 1.78–2.27 and mean component
variance 0.055–0.106 across seeds. The benchmark writes per-position
pre-activation percentiles and saturation alongside the policy margins.

The separate stack family has six fixtures. It includes the training
fixture, changes to physical card slots, reversal of stack order, and
two orders of a case where **both** Shocks target players and one is
nonlethal. The slot permutations preserve logits within numerical
tolerance. The original model tied the two counters in all six fixtures,
with 3/6 top-1 choices from menu order. All arguments models handled
reversed order. One seed missed both player-versus-player-target cases
(4/6, 6/6, 6/6). Entity mean selected 6/6 in all three seeds. These
are variants of a single tactical family.

The native inference microbenchmark ran five repeats of 18,000 calls
per model with three-action menus, in alternating model order. It included
feature encoding and neural inference. Median wall cost was **64.3 µs**
for the original checkpoint, **64.0–66.4 µs** for arguments, and
**61.7–62.6 µs** for entity mean. Timings cover these small menus. Full
games and wider menus may have different costs.

## Full-game pilot

The experiment uses `entity-mean`, random initial weights, normalized
Schema 5, the bounded neural PUCT teacher, menu caching, and tiered
training search. The 100 training and 5 validation games per matchup
produce 1,000 training games and 50 fixed-budget validation games.
The fitted candidate goes through the existing paired arena against
the initial checkpoint. The dataset, fit metrics, model files and arena
results are archived under the pilot output directory.

- `--mix-shards 4` shuffles examples across up to four loaded shards
  while preserving optimizer update count and processed examples.
- `--mask-cutoffs` retains visited policy targets, excludes missing
  terminal values from training and calibration, and reports genuine draws
  separately from caps.
- `--value-only-per-seat 4` adds a bounded sample of played positions
  with empty action menus from the existing pre-action observer. This
  includes roots skipped by policy sampling. The observer records the
  acting perspective at non-forced decisions. True forced decisions,
  intermediate rule states and the non-acting perspective are outside
  its current coverage.

The integration smoke test used 20 training and 10 validation games.
It saved 1,030 positions, including 56 with empty menus and 531 with
masked terminal values. A one-epoch fit completed with native export
parity. The smoke test checks data flow and does not measure playing
strength.

## Commands

Run from the repository root in PowerShell. The reference DLL and archive
in the first block are from the
[original tactical experiment](MCTS_TACTICAL_LEARNABILITY.md).

```powershell
$python = ".venv/Scripts/python.exe"
$build = "Cards/artifacts/stack-context-build"
$library = "$build/Release/cards_priority.dll"
$old = "Cards/artifacts/stabilization-groups-build"
$tools = "Cards/benchmark_suite/training_data"

cmake -S . -B $build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_tactical_benchmark --parallel 2 -- /nodeReuse:false
& "$build/Release/cards_tactical_benchmark.exe" --export-stack-variants "$build/stack-variants.bin"

foreach ($context in "arguments", "entity-mean") {
    foreach ($seed in 71..73) {
        & $python -B "$tools/fit_tactical_positions.py" --library $library `
            --reference-library "$old/Release/cards_priority.dll" --data "$old/real-tactics" `
            --output "$build/$context-$seed" --stack-context $context --seed $seed --updates 5000
    }
}

$models = @("$old/real-tactics/intensive-schema5-joint-71")
$models += foreach ($context in "arguments", "entity-mean") {
    foreach ($seed in 71..73) { "$build/$context-$seed" }
}
& $python -B "$tools/compare_stack_context.py" --library $library --fixtures "$build/stack-variants.bin" `
    --model @models --rounds 3000 --repeats 5
```

```powershell
& $python -B Cards/tools/learn_native.py --library $library --output "$build/full-game-pilot" `
    --schema 5 --stack-context entity-mean --relation-pooling mean --mean-entity-groups `
    --teacher puct-final-bounded --tiered-budgets --cache-menus --games 100 --validation-games 5 `
    --teacher-iterations 256 --arena-iterations 128 --worlds 4 --depth 12 --hidden 32 `
    --generations 1 --epochs 8 --patience 2 --mix-shards 4 --value-only-per-seat 4 `
    --turn-limit 50 --mask-cutoffs --game-timings --shard-size 10 --jobs 6 --pairs 40 --min-pairs 40
```

In the recorded run, stdout and stderr go to
`Cards/artifacts/stack-context-build/full-game-pilot.log`. The collector
prints game wall-time mean and maximum as each shard completes. Its
`collection.json` adds CPU time, medians, p90, p99, and the seed and status
of each split's longest game when collection finishes.
