# P0: controlled value-head isolation

Base: `20c62ba3ce8a6d622ec7f8a1212467dc59da54eb`. This adds diagnostic tooling only; it does not change search, training defaults, or any archived checkpoint. No experiment result is assumed.

## 1. Inputs and checks

Use the G5 weights/export from the existing archive and a frozen compatible training dataset (e.g. the G6 fitting archive). Supply **the original DLL whose SHA-256 appears in that dataset's manifest** for the two refits and gradient probe. Use a separate newly built DLL from `20c62ba` or its successor for the new native leaf/calibration APIs. Do not mix DLLs within an arena comparison.

The `benchmark_frozen_value.py` refit modes are now `--head-init existing` and `--head-init random`. The two lanes use the same seed, data order and fresh Adam state; the random initializer uses an independent RNG stream. Only `wv`/`bv` receive gradients. The checkpoint exported at the end deliberately has reset Adam moments and step, because head-only optimizer history is not joint-training history. Keep it as a diagnostic candidate, not an automatic self-play promotion.

The gradient probe reports disjoint batches sampled from a bounded shard subset per turn band, overall and for each shared layer. Auxiliary transition targets are excluded from both task gradients. Missing/zero gradients are counted as undefined directions, not as evidence of orthogonality. These are batch-level diagnostics, not independent samples of games.

Run from the root of the repository (PowerShell; set the four archive paths and new DLL to your actual paths):

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$archiveDll = 'PATH/TO/ARCHIVED/DLL/cards_priority.dll'
$newDll = 'PATH/TO/NEW/DLL/cards_priority.dll'
$data = 'PATH/TO/G6/fit-data'
$weights = 'PATH/TO/G5/checkpoint.npz'
$model = 'PATH/TO/G5/candidate.pv'
$out = 'Cards/artifacts/fitting/p0-value-isolation'
$common = @('--library', $archiveDll, '--data', $data, '--checkpoint', $weights, '--model', $model, '--seed', '71')
& $python -B -m pytest -q "$suite/test_value_head_diagnostics.py" "$suite/test_frozen_value_integration.py"
if ($LASTEXITCODE) { throw 'Value diagnostics regression failed' }
```

Keep the original archives read-only. Use a new `$out` for each run. The optional `--replay-data` flags must be identical across the two fitting lanes.

## 2. Gradient probe and isolated refits

```powershell
& $python -B "$suite/benchmark_frozen_value.py" @common --output "$out/gradients" --gradient-probe --scan-shards 24 --gradient-batches 16 --batch-size 64 --threads 4
if ($LASTEXITCODE) { throw 'Gradient probe failed' }
foreach ($init in 'existing', 'random') {
    & $python -B "$suite/benchmark_frozen_value.py" @common --output "$out/refit-$init" --head-init $init --epochs 8 --batch-size 64 --threads 4 --learning-rate 0.00025
    if ($LASTEXITCODE) { throw "Refit failed: $init" }
}
```

The two refits save their initial and per-epoch terminal MSE/Brier results and value spread, broken down by stage and matchup. They check all frozen weights, Python policy logits, native/Python predictions and unchanged native logits using validation menus. The selected epoch minimizes terminal validation MSE; epoch 0 is also eligible. The final held-out games must not be used to select the epoch.

## 3. Fixed-prior arena and mixing sweep

Run every lane against the same G5 prior with material leaves. This isolates value strength rather than comparing to a different policy. Use the same candidate settings, seeds, mirrored seat pairs and fixed search budget throughout. Alpha zero is a same-agent negative control. The `newDll` is used for **all** lanes in this section.

```powershell
$arena = @('--library', $newDll, '--baseline-model', $model, '--neural-value', '--final-neural-value', '--bounded-candidate', '--candidate-settings', '0', '0', '1', '--baseline-candidate-settings', '0', '0', '1', '--baseline-neural-leaf-weight', '0', '--worlds', '4', '--depth', '12', '--iterations', '128', '--turn-limit', '50', '--decision-limit', '8000', '--jobs', '8', '--pairs-per-matchup', '10', '--seed', '3480021400')
foreach ($alpha in '0', '0.25', '0.5', '0.75', '1') {
    & $python -B Cards/tools/evaluate_native_prior.py @arena --model $model --neural-leaf-weight $alpha --output "$out/alpha-$alpha"
    if ($LASTEXITCODE) { throw "Value blend failed: $alpha" }
}
foreach ($init in 'existing', 'random') {
    & $python -B Cards/tools/evaluate_native_prior.py @arena --model "$out/refit-$init/candidate.pv" --neural-leaf-weight 1 --output "$out/arena-refit-$init"
    if ($LASTEXITCODE) { throw "Refit arena failed: $init" }
}
```

Use the same commands with a fresh output directory and independent seed (e.g. `3481021400`) to confirm the prespecified important comparisons. Do not choose a production alpha from the screening arena: blending is diagnostic only. Report incomplete games separately from genuine draws and report the paired score/interval, including any neural fallbacks. If candidates differ in cost, run a separate equal-time comparison before drawing a deployment conclusion.

## 4. Live-root calibration and sampled search-leaf distributions

```powershell
foreach ($init in 'existing', 'random') {
    & $python -B "$suite/benchmark_value_calibration.py" --library $newDll --policy $model --refitted "$out/refit-$init/candidate.pv" --output "$out/calibration-$init" --games-per-matchup 10 --iterations 128 --seed 3480041400
    if ($LASTEXITCODE) { throw "Calibration failed: $init" }
}
& $python -B "$suite/benchmark_search_leaves.py" --library $newDll --model $model --output "$out/leaves-original" --iterations 128 --seed 3480051400
if ($LASTEXITCODE) { throw 'Original leaf probe failed' }
foreach ($init in 'existing', 'random') {
    & $python -B "$suite/benchmark_search_leaves.py" --library $newDll --model "$out/refit-$init/candidate.pv" --output "$out/leaves-$init" --iterations 128 --seed 3480051400
    if ($LASTEXITCODE) { throw "Leaf probe failed: $init" }
}
```

Calibration uses identical live roots within each calibration run, a fixed policy/material teacher, and completed terminal outcomes. Search-leaf probes use actual sampled search leaves, but the leaves need not match across model variants even when the game seeds match. Neither material evaluation nor outcomes from a different branch are ground-truth labels for sampled leaves. Compare distributions and saturation by turn, phase and decision; compare the sampled leaf distribution to the archived training roots before deciding on new training data.

## 5. Decision after measurement

- If a frozen refit materially improves playing strength, investigate optimizer settings and value objectives first.
- If both frozen refits fail, this does not prove a shared representation bottleneck; compare leaf/target coverage and test a small nonlinear value head before a full encoder rewrite.
- Persistent negative shared cosine together with worse policy/value performance motivates a controlled shared-vs-separated head experiment. A negative cosine alone is insufficient evidence.
- Keep the original G5, G6, and the heuristic reference as frozen controls. Do not promote diagnostic checkpoints or generate a new generation until the evidence is reviewed.

## 6. Automated arena matrix and paired comparisons

After both refits complete, the following replaces the manual arena loops in section 3.
It checks both refit model hashes and policy parity reports, records all commands and
input model hashes before execution, and writes separate logs for each lane. The
output directory must be new; interrupted runs retain their logs and are not silently
resumed. Use the existing manual commands to finish an interrupted lane if needed.

```powershell
& $python -B -m pytest -q "$suite/test_compare_value_arenas.py"
if ($LASTEXITCODE) { throw 'Paired arena tests failed' }
& $python -B "$suite/run_value_arenas.py" --library $newDll --model $model --refit-existing "$out/refit-existing" --refit-random "$out/refit-random" --output "$out/screen" --pairs-per-matchup 2 --iterations 128 --jobs 8
if ($LASTEXITCODE) { throw 'Arena screen failed' }
```

This small screen runs 280 games across the seven lanes (10 matchups, two mirrored
pairs per matchup). It is only a smoke test. Use ten pairs per matchup and an independent
seed for confirmation; record which comparisons matter before inspecting the screen.
The script does not promote any checkpoint. Add `--open-lists` only if that is the
intended common information regime.

`comparison.json` measures each lane's score difference against the original G5
neural-value lane (`alpha-1`), with the same fixed G5 material-leaf opponent throughout.
A positive `paired_delta` favors the candidate lane. The bootstrap resamples mirrored
pairs within matchup, rather than treating individual games or the two arena scores as
independent. Only pairs completed in both lanes contribute to that estimate. The
`all_scheduled_delta_bounds` field gives conservative lower and upper score differences
when every cutoff can have any outcome in [0,1]. It is a sensitivity interval, not a
confidence interval. Wide bounds or a small number of common completed pairs weaken
conclusions. Intervals are exploratory and not corrected for multiple comparisons.

For manually executed arenas use the same comparison tool directly:

```powershell
& $python -B "$suite/compare_value_arenas.py" --reference "$out/alpha-1" --lane "$out/alpha-0" --lane "$out/arena-refit-existing" --lane "$out/arena-refit-random" --output "$out/paired-comparison.json"
```

The comparator rejects differences in the game schedule, baseline hash, library hash,
search budget, information regime or candidate options. It does not independently
prove that policy weights match between arbitrary exports; the runner requires the
refit parity reports for this reason. Send `comparison.json`, the per-lane
`summary.json` files and the refit/gradient summaries for the next design decision.
