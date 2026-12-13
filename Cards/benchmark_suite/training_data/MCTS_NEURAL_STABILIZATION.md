# Neural state saturation

The Schema 5 pilot uses the archived paired 60-game dataset, width 32, the
same initialization per seed, batch size 48, learning rate .001, transition
weight .25, and two epochs. The archived teacher games, training masks and
validation positions are unchanged. Each fit saves the initialization, the
first and fifth updates, both epoch checkpoints, and the checkpoint with
the lowest validation policy cross-entropy plus value MSE.

The state projection receives one sum of relation rows and 12 separate
sums of entity groups. Relation-only mean pooling removed the largest
contribution from the first sum. The entity group sums then dominated the
state projection. Averaging each group keeps row counts in the existing
`log1p(count)` features. Groups with zero rows retain zero outputs.
Action arguments, semantic bundles, and relation endpoints retain their
existing representations.

`CARDPV06` and `CARDPV07` preserve sum pooling. `CARDPV08` records the feature
schema and relation function. `CARDPV09` also specifies mean entity groups.
NumPy training checkpoints record the corresponding settings. The training
tool checks warm starts for compatibility and verifies their exported policy
logits and values against C++ on archived rows. Legacy sum-pooling exports
remain the default in the training and generation commands.

## Pilot results

The seed 71 profile used all 535 validation positions. Saturation is the
fraction of state coordinates with absolute activation at least 0.99.
The Brier score uses positions with a terminal result and expresses
value as expected score on the 0–1 scale.

| Schema 5 configuration | Stage | Saturation | Effective rank | Brier |
| --- | --- | ---: | ---: | ---: |
| Original sums | Selected epoch | 99.14% | 1.25 | .3010 |
| Mean relations, summed entities | Selected epoch | 99.00% | 1.00 | .2424 |
| Mean relations and entity groups | Initialization | 0.00% | 9.68 | .2536 |
| Mean relations and entity groups | After first update | 0.00% | 9.38 | .2545 |
| Mean relations and entity groups | After fifth update | 0.00% | 9.67 | .2942 |
| Mean relations and entity groups | Epoch 1, selected | 0.00% | 9.98 | .2536 |
| Mean relations and entity groups | Epoch 2 | 0.08% | 9.73 | .2766 |

The same 535-position diagnostic on seeds 72 and 73 found 100% saturation
with sums, compared with 0.50% and 0.67% with both means. Effective rank
increased from about 1 to 8.00 and 9.88. Brier worsened from .2500 to .2644
and from .2509 to .2716, respectively.

On the same 48 archived positions, Schema 5's square-root and logarithmic
relation-only variants remained 98.89% and 100% saturated. An independent
96-position subset from the larger archive, scored with the 60-game
checkpoints, gave 98.83% saturation for sum, 99.06% for mean relations
alone, and 0% for dual mean. The last variant had effective rank 8.48.

The 535-position validation set has no turns at or above 30. A separate
white–red replay tested live positions on turns 8, 20, 38 and 44. Dual
mean pooling had zero saturated coordinates on all four, including
the 263-entity, 1,246-relation position on turn 44. The two comparison
models each saturated all 32 coordinates at turns 38 and 44. On turn 44,
the normalized value spanned .0536 across the observed successors,
compared with 0 for the sum model. The ordering agreed with the 512-trajectory
reference on 29.4% of 153 pairs. The model now separates these states,
and ranking them correctly remains an open quality problem.

The following head-to-head counts favor the dual-mean model in the first
column of each result. Each seed has 40 games with mirrored seats, across
four red matchups. The pilot also used red for fit validation on different
games. The final 600-game experiment reserves red as a different split.

| Initialization seed | Direct atomic policy, wins–losses | Full bounded PUCT at 24 trajectories, wins–losses |
| --- | ---: | ---: |
| 71 | 6–34 | 32–8 |
| 72 | 0–40 | 16–24 |
| 73 | 26–14 | 25–15 |
| Total | 32–88 | 73–47 |

In the seed 71 bounded arena, using only the normalized value against the
sum model's learned value yielded 29 wins, 9 losses and 2 caps. Using only
the priors with material leaves yielded 17 wins and 23 losses. The neural
leaf tactical pass rate went from 202/304 to 218/304. The same dual-mean
checkpoint with material leaves scored 250/304. These mixed outcomes keep
dual mean as an opt-in model setting.

The dual-mean checkpoint selected at epoch one had better Brier than epoch
two. In a separate diagnostic arena, epoch two beat epoch one 22–18
at 24 trajectories. The result is small and shows why validation loss
and arena results should be reported together, with another split if the
arena is used to select checkpoints.

The relation-only experiment isolated graph factorization from numerical
normalization at seed 71. Each row has 40 games at 24 trajectories.

| Candidate | Baseline | Wins–losses |
| --- | --- | ---: |
| Schema 4 mean | Schema 4 sum | 32–8 |
| Schema 5 mean | Schema 5 sum | 19–21 |
| Schema 5 mean | Schema 4 mean | 13–27 |
| Schema 5 sum | Schema 4 sum | 31–9 |
| Schema 5 square root | Schema 5 sum | 18–22 |
| Schema 5 log-scaled mean | Schema 5 sum | 24–16 |

The native packed-row benchmark used 12 positions, 3,105 relations and
39 actions with identical parameters and inputs. Median process CPU was
95.7 ms per batch for sum and 87.9 ms for dual mean. The timed work
includes the entire packed forward pass. The small extra normalization
cost was beneath the run's timing variability. On 40 live checks across
two deck pairings and both visibility modes, dual-mean Python and C++
outputs agreed to a maximum absolute error of `8.88e-16`.

The diagnostic JSON, native tactical CSVs and arena summaries for these
results are under `Cards/artifacts/stabilization-groups-build`. The two
first-round relation-only fit directories are under
`Cards/artifacts/stabilization-build/pooling-60/seed-71`.

## Larger archive, first epoch

The matched seed 71 fits reused the 600-game archive with 13,599 training
positions. Saturation and calibration after one epoch use all 1,284
positions from 48 validation games. Red is reserved for the final paired
arena. The frozen teacher had previously seen red.

| Pooling | State saturation | Effective rank | Validation Brier | Policy top-1 |
| --- | ---: | ---: | ---: | ---: |
| Sums | 99.99% | 1.00 | .2500 | 65.97% |
| Mean relations and entity groups | 0.00% | 4.79 | .2117 | 86.29% |

## Larger archive, completed comparison

All six two-epoch fits and all paired arenas completed. Each initialization
used 80 mirrored games across four red matchups. The table gives dual-mean
wins, original-sum wins and capped games.

| Initialization seed | Direct policy | Full bounded PUCT, 24 trajectories |
| --- | ---: | ---: |
| 71 | 58–22–0 | 49–22–9 |
| 72 | 36–42–2 | 36–44–0 |
| 73 | 36–44–0 | 47–33–0 |
| Total | 130–108–2 | 132–99–9 |

With caps scored as half a point, the totals represent 54.58% and 56.88%.
The mean paired score for full PUCT was 59.58% after excluding incomplete
mirrored pairs. Across seeds it ranged from 45.0% to 75.0%.

The final selected checkpoints were also evaluated on the same independent
96-position subset. This table uses the subset for each seed.

| Seed | Sum saturation | Dual-mean saturation | Sum Brier | Dual-mean Brier |
| --- | ---: | ---: | ---: | ---: |
| 71 | 99.94% | 0.20% | .2499 | .2098 |
| 72 | 100.00% | 1.95% | .2499 | .1959 |
| 73 | 100.00% | 5.14% | .2503 | .2066 |

The artifacts are under `Cards/artifacts/stabilization-groups-build/group-mean-600`
and in `group-mean-600-selected-latents.json` in the same build directory.
The numerical benefits replicated. Winning strength still varies by
initialization, and the pooled result uses a single held-out deck family.

## Reproduce the experiment

Run from the repository root in PowerShell. Use the original DLL that
produced the dataset for decoding the archived semantic bundles.

```powershell
$python = ".venv/Scripts/python.exe"
$source = "Cards/artifacts/schema5-build/red-holdout"
$dataLibrary = "Cards/artifacts/schema5-build/Release/cards_priority.dll"
$build = "Cards/artifacts/stabilization-groups-build"
$library = "$build/Release/cards_priority.dll"
$suite = "Cards/benchmark_suite/training_data"

cmake -S . -B $build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --parallel 3 -- /nodeReuse:false
ctest --test-dir $build -C Release --output-on-failure

$env:CARDS_POOLING_TEST_LIBRARY = (Resolve-Path $library).Path
& $python -B -m pytest "$suite/test_relation_pooling.py" "$suite/test_learning_curve.py" -q -p no:cacheprovider

$common = @("--source", $source, "--library", $library, "--dataset-library", $dataLibrary)
& $python -B "$suite/run_pooling_stabilization.py" @common --output "$build/relation-matrix" --seeds 71 72 73 74 75 --head-ablations --tactical "$build/Release/cards_tactical_benchmark.exe"
& $python -B "$suite/run_pooling_stabilization.py" @common --output "$build/group-matrix" --seeds 71 72 73 --variants 5-sum 5-mean 5-mean-groups
```

The benchmark preserves interrupted fit attempts and skips completed fits
that match the archived dataset and pooling settings. Use a new output
directory for different arena seeds, limits or game counts.

```powershell
$fit = "$build/group-matrix/seed-71/5-mean-groups"
$snapshots = foreach ($label in "initial", "batch-001", "batch-005", "epoch-001", "epoch-002") {
    "--checkpoint", "$fit/weights/$label.npz"
}
& $python -B "$suite/profile_pooling_training.py" --data "$source/schema-5/data" --dataset-library $dataLibrary @snapshots --output "$build/group-latents.json"
& "$build/Release/cards_tactical_benchmark.exe" --leaf-value-study "$fit/agent.pv" --bounded-leaf --iterations 24 --worlds 4 --depth 12 --reference-iterations 128
& $python -B "$suite/benchmark_pooling_inference.py" --data "$source/schema-5/data" --dataset-library $dataLibrary --library $library --checkpoint "$fit/weights/initial.npz" --output "$build/packed-inference.json"
```

The bounded tactical study runs complete plans and reports the scripted
expected action for each fixture and seed. Its reference search uses the
same model's prior and material values at 128 trajectories. The direct policy
arena is complementary because it scores atomic requests and makes its own
opening decisions. Its scores should be interpreted separately from the
bounded search ablations.

## Value objective

The experimental `train --value-objective bce` flag uses the expected-score
logit `2u` for pre-activation `u`. The output is still `tanh(u)`. The gradient
toward a signed outcome is `value - outcome` before applying sample and
objective weights. This addresses confident errors at the value output.
The pooled state projection has its own saturation mechanism.

```powershell
& $python -B "$suite/run_pooling_stabilization.py" @common --output "$build/value-objectives" --seeds 71 --variants 5-sum 5-sum-bce 5-mean-groups 5-mean-groups-bce
```

The objective comparison keeps checkpoint selection on validation
cross-entropy plus MSE. All four fits use the same targets, so the existing
cutoff label treatment stays comparable. That label policy, training-only
shard mixing, and value coverage at forced and intermediate states are
independent questions from the subsequent technical review.

In the seed 71 pilot, BCE retained the correct output gradient at a
deliberately saturated wrong prediction. It did not prevent the original
sum-pooling state embedding from saturating. With both pools averaged,
BCE tied the MSE model 20–20 at 24 trajectories, and both selected the
expected action in 218/304 bounded neural tactical trials. BCE with
original sums lost its matched arena 8–32. MSE remains the default.

## Training review checks

- Both collected Schema 5 archives contain zero capped value targets among
  their 1,330 and 13,599 training positions. Current code can still assign
  the same negative label to both seats when a game is capped. That would
  matter in experiments that actually contain such games.
- All 342 and 3,424 policy-weighted roots in these two archives revisited at
  least one action. First visits constituted about 1.58% and 1.56% of
  total saved root visits. These counts leave candidate quality and whether
  the improved policy actually ranks better moves open.
- The collector requires at least two covered actions, including for
  value-weighted positions. The fit batches draw from one shard at a time.
  The value distribution and batch correlations can now be studied with
  the pooling failure controlled.

The [native tactical learnability benchmark](MCTS_TACTICAL_LEARNABILITY.md)
tests the resulting architecture on independently supervised game positions.
