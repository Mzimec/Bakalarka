# P1.1 — Explicit skipped-untap coverage (Schema 5)

## Scope and compatibility

P0.2 measured 1,445 skipped-untap rejections among 1,466 failed leaf inferences.
The old encoder deliberately rejected these states because the pending effect was
not represented. Removing the guard alone would introduce state aliasing.

Feature flag **16** opts into encoding `skip_untap` for visible physical cards on
the battlefield. It uses the otherwise zero last base column on physical card
rows; the same column retains its original "resolves next" meaning on stack-item
rows. The existing card and stack markers disambiguate these entity types. All
normal-state features and dimensions remain unchanged. Other rejection guards
remain in force. The Python reference engine's feature producer is unchanged;
this is an extension of the native encoder. No rule or heuristic changes.

Existing exports and datasets retain their original semantics. New native
Schema 5 exports with flag 16 require a new DLL. Collection records this flag in
`dataset.json`; the existing replay compatibility guard rejects mismatched flags
or DLLs. `train_native.py collect` and `learn_native.py` accept the explicit
`--skip-untap-features` option. Subsequent exports use the dataset's flags.
Use a new run directory and fresh compatible data; do not resume the old archive.

The diagnostic export changes only the header, not the model weights. Its
predictions for newly supported states are **untrained**, so do not promote this
model based on the coverage test. A trained model and a full fallback audit are
still needed before strict neural-only search.

## PowerShell from repository root

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p11-encoder-coverage-build'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$model = $state.best.model
$dll = "$build/Release/cards_priority.dll"
$test = "$build/Release/cards_priority_test.exe"
$out = 'Cards/artifacts/fitting/p11-encoder-coverage'
$coverage = "$out/coverage-untrained.pv"

& $python -m pytest -q "$suite/test_encoder_coverage.py" --basetemp=.pytest_tmp
cmake --preset msvc-x64 -B $build -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority cards_priority_test --parallel 4
& $test
& $python -B "$suite/benchmark_encoder_coverage.py" prepare --model $model --output $coverage
& $test --check-coverage-model $model $coverage
```

The fixture checks the same state with and without a pending skipped untap,
from both players' perspectives. It verifies legacy rejection, coverage success,
normal-state feature and prediction parity, the affected card feature and
finite value/policy inference. The portable export header tests do not require a
DLL; the executable test does.

```powershell
& $python -B "$suite/benchmark_encoder_coverage.py" probe `
    --library $dll --model $model --coverage-model $coverage `
    --output "$out/smoke" --iterations 32 --pairs-per-matchup 1

& $python -B "$suite/benchmark_encoder_coverage.py" probe `
    --library $dll --model $model --coverage-model $coverage `
    --output "$out/full" --iterations 128 --pairs-per-matchup 2
```

The two lanes use the same matchup/seed/starting-seat schedule, not necessarily
identical trajectories or leaf positions. Each lane separately checks existing
score-only/embedding diagnostic parity on its first match. The full probe plays
40 games per lane plus one parity game per lane. Inspect `summary.json`,
`legacy.json` and `coverage.json`. Expect zero skipped-untap rejections with the
new feature. Legacy rejection count must be positive for the live experiment
to have exercised that case; otherwise the fixture is the only direct evidence.
The runner records other failure categories rather than concealing them.

Remaining work: classify unsupported decision kinds, explicitly support or
handle those decisions, audit policy and candidate-generation fallback paths,
and implement strict neural-only search. No new large training run yet.
