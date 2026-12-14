# P0.3a: G5 search scale ablation

Purpose: separate the effect of exploration/value scale from learning and material
blending. Keep the existing Schema 5 G5 model, native candidate options `(0,0,1)`,
closed deck lists, four sampled worlds, depth 12, settlement 8, turn limit 50 and
per-seat decision limit 8000. No new training data or model export is needed.

## Implementation contract

- New match-only ABI `cards_play_candidate_scaling_match`: two per-seat arrays,
  `value_scales` in `(0,1]`, `puct_multipliers` in `(0,16]`, plus an optional
  canonical root report. Both seats must use bounded final-neural Schema 5.
- Successful nonterminal neural evaluations are multiplied before backup. Exact
  terminal rewards are unchanged. Existing material fallbacks are unscaled and
  counted; this is **not** the future strict neural-only mode.
- The neural PUCT bonus is multiplied at selection. The original coefficient
  is `sqrt(2)` in `sqrt(2 * parent_visits)`; multiplier 1 preserves it. Forced
  first visits of unvisited actions and candidate generation are unchanged.
- No changes to model layout, fitting, previous public ABI or ordinary default
  search configuration. Root rows use the existing canonical policy-action
  grouping; they are not all legal game actions or all individual plans.
- Fixed trajectory budget, not equal-time strength. Search timings include
  native root reporting, not Python observer processing; game wall time includes
  diagnostics. Do not compare directly with previous uninstrumented timing.

## 1. Build and regression tests (PowerShell, repository root)

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p03a-search-scaling-build'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$model = $state.best.model
$dll = "$build/Release/cards_priority.dll"
$out = 'Cards/artifacts/fitting/p03a-search-scaling'

& $python -m pytest -q "$suite/test_search_scaling.py" --basetemp=.pytest_tmp
if ($LASTEXITCODE) { throw 'Scaling numerical tests failed' }
cmake --preset msvc-x64 -B $build
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build $build --config Release --target cards_priority --parallel 4
if ($LASTEXITCODE) { throw 'Build failed' }
if (!(Test-Path $model) -or !(Test-Path $dll)) { throw 'Missing model or DLL' }
```

Keep the previous leaf-distribution build intact. Use a fresh output directory
for every run. Failed or partial lanes are intentionally not silently resumed.

## 2. Smoke: 60 arena games at 32 trajectories, plus 7 parity games

```powershell
& $python -B "$suite/benchmark_search_scaling.py" `
    --library $dll --model $model --output "$out/smoke" `
    --iterations 32 --pairs-per-matchup 1 --jobs 8 `
    --lanes puct-2 value-0.5
if ($LASTEXITCODE) { throw 'Scaling smoke failed' }
```

The first match of each lane is also played without root reporting. The default
lane is replayed with the original candidate API. Compare deterministic action
and search-work fingerprints and final match reports (exclude timing). The A/A
lane also verifies that mirrored candidate labels do not change the match.
If a parity check fails, stop and retain the traceback. No arena result from a
failed run should be promoted. With one pair per matchup, no bootstrap CI is
reported; this run is for integration, not selecting settings.

## 3. Screen: 280 arena games at 128 trajectories, plus 15 parity games

```powershell
& $python -B "$suite/benchmark_search_scaling.py" `
    --library $dll --model $model --output "$out/screen" `
    --iterations 128 --pairs-per-matchup 2 --jobs 12 `
    --seed 3484051400
if ($LASTEXITCODE) { throw 'Scaling screen failed' }
```

All seven lanes directly play the same unscaled G5 opponent, using the same
seed/starting-seat schedule, with the candidate assigned to both seats per seed.
The default lane is A/A. The independent seeds here differ from the P0.1/P0.2
runs and the smoke run. This comparison is *not* numerically the same estimand
as P0.1's difference of scores against a fixed material opponent.

| Lane | Successful neural leaf scale | PUCT multiplier |
|---|---:|---:|
| reference | 1 | 1 |
| puct-1.5 | 1 | 1.5 |
| puct-2 | 1 | 2 |
| puct-4 | 1 | 4 |
| value-0.5 | 0.5 | 1 |
| value-0.25 | 0.25 | 1 |
| value-0.5-puct-1.5 | 0.5 | 1.5 |

## 4. Interpret and confirm

Send `screen/summary.json`, `screen/parity.json`, and optionally archive the
whole screen directory including per-lane `games.jsonl` for paired analyses.
The report contains model/DLL hashes, schedule, completed pair score, uncertainty,
cutoff sensitivity bounds, per-matchup scores, and both seats' root metrics:

- Visited and reported canonical actions, coverage, root visits.
- Visit entropy normalized by log of reported action count, effective action
  count, top visit share.
- Range and best-two gap of visited Qs, visit-weighted Q standard deviation.
- Search trajectory/advance/node counts and timing, neural/fallback counts.
- Aggregation overall, by turn band, and by decision code. Metrics are root
  means, not independent samples or causal comparisons of identical positions.

Use the screen only to nominate candidates. Confirm selected lanes with an
independent seed and more pairs per matchup, e.g. (replace lane names by the
predeclared selected settings after reading the screen):

```powershell
& $python -B "$suite/benchmark_search_scaling.py" `
    --library $dll --model $model --output "$out/confirmation" `
    --iterations 128 --pairs-per-matchup 10 --jobs 12 `
    --seed 3485051400 --lanes puct-2 value-0.5
```

No multiple-comparison correction is applied. The bootstrap resamples mirrored
pairs within matchup; with only two pairs per matchup the screen interval can
be unstable. Cutoffs are not draws or losses: conditional complete-pair scores
and worst/best all-scheduled score bounds are both reported. Do not infer
improvement merely from higher entropy or more visited actions. Do not promote
or start G7 before reviewing evidence. If a candidate improves against G5,
compare against the fixed material control separately to test whether it
addresses the original P0.1 strength gap.
