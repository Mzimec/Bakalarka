# P0.3b: frozen-encoder value target ablations

Compare MC, current-root mixtures and retained-root TD(lambda) using either archived search Q or immutable G5 predictions. The same G5 encoder, policy, initial head, Adam reset, batch order, learning rate and fixed final epoch are used for every lane. The original model and archive are read-only. No C++ changes. Existing frozen-value behavior is unchanged without `--target-lane`.

The default lanes are MC, current search mixtures 0.25/0.5, TD-search lambda 0.5/0.8, TD-frozen lambda 0.5/0.8. The search signal is the archived teacher's visit-weighted root Q, not ground truth or necessarily the current G5 prediction. TD is a retained-root trace, not exact decision-level TD: no discount per skipped decision, same-seat perspective, terminal anchor at the last retained root. Cheap roots have zero bootstrap confidence, and value-only rows retain terminal labels. Masked outcomes are excluded from fitting. The experiment rejects a game/seat split across shards within an archive/matchup. Replay archives must have compatible feature manifests. This does not train hypothetical search leaves or change the shared encoder.

## Run (PowerShell from repository root)

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$archiveDll = $state.options.library
$data = "$archive/generation-004/fit-data"
$weights = $state.best.weights
$model = $state.best.model
$dll = 'Cards/artifacts/p03a-search-scaling-build/Release/cards_priority.dll'
$out = 'Cards/artifacts/fitting/p03b-value-targets'
$common = @('--archive-library', $archiveDll, '--library', $dll, '--data', $data, '--checkpoint', $weights, '--model', $model, '--threads', '4')
& $python -m pytest -q "$suite/test_value_targets.py" --basetemp=.pytest_tmp
& $python -B "$suite/run_value_targets.py" @common --output "$out/smoke" --epochs 1 --lanes td-search-0.5 td-frozen-0.5 --pairs-per-matchup 0
```

Smoke fits three lanes over the full retained archive, without arena games. Each lane repeats packing; this deliberately reuses the already validated frozen-head fitter instead of introducing a new embedding cache. Add `--replay-data PATH` only for compatible, nonoverlapping archives. The default generation-004 fit-data is the same dataset as P0.1, not necessarily every unique game in the entire G0-G6 history.

```powershell
& $python -B "$suite/run_value_targets.py" @common --output "$out/screen" --epochs 8 --pairs-per-matchup 2 --iterations 128 --jobs 12 --seed 3485051400
```

Screening uses eight lanes (seven fitted models and unmodified G5), 40 games each, 320 total. All face the same fixed G5 prior/material-leaf opponent. Comparison is paired versus original and MC, with cutoff bounds and exploratory bootstrap intervals. No multiplicity correction; confirm promising lanes on independent seeds. No automatic promotion. For confirmation, use a fresh output directory and seed, `--lanes` with selected lanes (MC is always included), and `--pairs-per-matchup 10`; the deterministic fits are repeated.

Send `fits.json`, `comparison.json` and `plan.json`. `target_counts` includes per-stage sum of squared target shifts from terminal outcomes and counts; divide by count to obtain mean squared shift. These shifts are not prediction errors. Validation remains against real terminal outcomes. Existing heuristic fallbacks are unchanged. The local numerical tests do not substitute for actual archived data/export parity and native arena checks.
