# P1.2 — Strict neural inference (bounded PUCT)

Base commit: `ad0c9b763702a15e878639d0d3f14a9a088985c4`.

## Contract

Both seats must use Schema 5 `ismcts_final_neural_bounded` with neural PUCT.
On the first rejected post-pregame policy or value inference, unwind the entire
sampled search, do not commit its root action or emit a target for it, and report
`MatchStatus::aborted` with `NativeNeuralFailure`. There is no heuristic retry,
material substitution, or zero-valued replacement. Terminal rewards and forced
rules transitions are not neural inference failures. The old APIs remain permissive.

This does **not** yet remove ranked candidate generation, combat/mana plan
construction, or the pregame heuristic policy. Those are P1.3. The coverage model
from P1.1 has unchanged G5 weights and is not trained on the added feature.

## Windows PowerShell

Run from the repository root:

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p12-strict-neural-build'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$model = $state.best.model
$coverage = 'Cards/artifacts/fitting/p11-encoder-coverage/coverage-untrained.pv'
$dll = "$build/Release/cards_priority.dll"
$out = 'Cards/artifacts/fitting/p12-strict-neural'

& $python -m pytest -q "$suite/test_strict_neural.py" --basetemp=.pytest_tmp
cmake --preset msvc-x64 -B $build -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority cards_priority_test --parallel 4
& "$build/Release/cards_priority_test.exe"
& "$build/Release/cards_priority_test.exe" --check-coverage-model $model $coverage

$common = @('--library', $dll, '--model', $model, '--coverage-model', $coverage)
& $python -B "$suite/benchmark_strict_neural.py" @common --output "$out/smoke" --iterations 32 --pairs-per-matchup 1
& $python -B "$suite/benchmark_strict_neural.py" @common --output "$out/full" --iterations 128 --pairs-per-matchup 2 --require-legacy-failure
```

The full benchmark uses the P1.1 seed schedule by default: 10 matchups, two
seeds, two starting seats, two model variants, two inference modes. There are
160 match attempts, some intentionally aborted. For each fixed seed/model:

* Without a permissive fallback, strict must reproduce the complete action and
  search-counter trace and match report.
* Otherwise strict must abort at the first fallback's root, with the same
  committed prefix; policy/value failure kind must agree with the permissive
  root's counters. A new stricter nonfinite rejection without a legacy fallback
  is reported as a mismatch, not hidden.
* No committed post-pregame strict root may have a heuristic inference fallback.

Inspect `summary.json` plus `legacy.jsonl` and `coverage.jsonl`. A coverage
rejection is a diagnostic to investigate, not proof of failure of the guard.
The benchmark does not establish model quality or all-state coverage.

## Collection

`train_native.py collect --strict-neural` selects the new training entry point.
It requires Schema 5, `puct-final-bounded`, a teacher model, and no opponent
mixing. Existing exploration, tiered budget, and menu caching options still
apply. It fails the collection when inference fails instead of keeping a
potentially biased subset of games; the rejected game's buffered samples are
not returned by `play_stratified`. Other previously completed shards may remain.
The dataset manifest records `strict_neural: true`, and replay mixing checks
this field. `learn_native.py` and its promotion arenas are not switched to strict
by this patch. Do not start a large new self-play training run yet.
