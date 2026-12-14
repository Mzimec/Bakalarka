# P0.2 — Training-root / search-leaf distribution probe

This experiment is diagnostic, not a new training generation. It compares the
fixed G5 state embedding used by the scalar value head on archived roots and
actual final nonterminal MCTS leaves. It leaves the original score-only probe
and the production match API intact. Build a separate DLL; do not overwrite a
DLL that a confirmation arena is using.

## Windows / PowerShell

Run from the repository root, after applying the P0.2 patch. The paths below
reuse the same archive/model variables from the P0.1 refit experiment.

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$archiveDll = $state.options.library
$data = "$archive/generation-004/fit-data"
$weights = $state.best.weights
$model = $state.best.model

& $python -m pytest -q "$suite/test_leaf_distribution.py" --basetemp=.pytest_tmp
if ($LASTEXITCODE) { throw 'Leaf distribution tests failed' }

# Same generator as msvc-x64, with a new, independent build directory.
$build = 'Cards/artifacts/p02-leaf-distribution-build'
cmake --preset msvc-x64 -B $build
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build $build --config Release --target cards_priority --parallel 4
if ($LASTEXITCODE) { throw 'Build failed' }
$newDll = (Get-ChildItem $build -Recurse -Filter cards_priority.dll |
    Where-Object { $_.Directory.Name -eq 'Release' } |
    Select-Object -First 1).FullName
if (-not $newDll) { throw 'Diagnostic DLL not found' }

foreach ($path in @($archiveDll, "$data/dataset.json", $weights, $model, $newDll)) {
    if (-not (Test-Path $path)) { throw "Missing input: $path" }
}
$common = @('--archive-library', $archiveDll, '--library', $newDll,
    '--data', $data, '--checkpoint', $weights, '--model', $model, '--threads', '4')
```

The archive DLL must have exactly the SHA-256 recorded by `dataset.json`.
The diagnostic DLL must include `cards_play_candidate_embedding_probe`.
The script also re-exports the checkpoint and verifies byte identity with the
G5 model. It checks that native leaf embeddings reproduce native scalar scores.
On the first game, it repeats the original score-only probe and verifies the
sequence of successful observations and the complete reported match counters.

### Smoke / full run

```powershell
$out = 'Cards/artifacts/fitting/p02-leaf-distribution'
& $python -B "$suite/benchmark_leaf_distribution.py" @common `
    --output "$out/smoke" --iterations 32 --roots-per-stage 256 `
    --leaves-per-stage 512 --pairs-per-matchup 1
if ($LASTEXITCODE) { throw 'Leaf smoke failed' }

& $python -B "$suite/benchmark_leaf_distribution.py" @common `
    --output "$out/full" --iterations 128 --roots-per-stage 2048 `
    --leaves-per-stage 4096 --pairs-per-matchup 2
if ($LASTEXITCODE) { throw 'Leaf probe failed' }
```

Smoke plays 20 games (plus one parity replay), full plays 40 (plus one parity
replay), serially. They do not train anything. Keep the two original libraries
and G5 artifacts unchanged. Use new output directory names for retries, as the
script intentionally refuses to overwrite an existing report directory.

## Outputs

- `summary.json`: archive/probe provenance, sample counts, inference failure
  reasons by decision/phase/perspective, embedding-value parity, per-stage and
  per-request distribution comparisons, per-game local branch diagnostics.
- `embeddings.npz`: bounded uniform reservoir samples of eligible training and
  validation roots and successful final leaf visits, separately per turn band.
  Keys are `<split>_<stage-index>_<field>` (`train`, `validation`, `leaves`).
  Includes row/shard references or seed/starter/root/trajectory/world IDs.
- `verified-reference.pv`: byte-identical verification export; not a new model.

## Interpretation

`distribution.<stage>.by_decision.<decision>.viewer_is_actor` is the primary
comparison. Distances are exact RMS Euclidean nearest-neighbor distances in
G5's fixed hidden state space. Both validation and leaf samples use the same
training reference. The validation 95th percentile is an empirical reference
threshold, not a statistical confidence interval or proof of extrapolation.
Compare `leaf_fraction_above_p95` with the validation fraction, noting sample
sizes and request/phase mix. A minimum group size avoids treating tiny samples
as reliable. `viewer_is_not_actor` is deliberately separate: training states
are encoded from the deciding player's perspective, while search leaves can
be evaluated for the other player. Stage sampling caps alter pooled proportions;
use population counts for request frequencies. Distances are descriptive and
nearby observations from the same game are not independent.

`leaf_probe.failures_by_context` reports the first actual rejection reason from
the projection or forward pass (including unsupported request, partial discard,
layer changes, draft spell, extended stack and skip-untap cases). It counts
all attempted nonterminal final neural leaf evaluations, not just sampled
embeddings. It excludes terminal backups and early auxiliary evaluations. It
does not yet classify prior/menu fallback reasons. A failed leaf has no neural
embedding and is not included in the distance or branch calculations.

Local branch comparisons group successful visits by the same live root and
sampled world, and only use edges originating at root node 0. Branches need
at least four successful observations by default. Neural/material mean score
rank disagreements are descriptive, not action-value errors: search visitation,
leaf depths and terminal inclusion differ, and material is not ground truth.
Do not label hypothetical leaves with the outcome of the live game.

There is no GPU dependency and no change to the model architecture, candidate
policy, backup formula or fallback behavior. A subsequent controlled experiment
should obtain independent target values for matched leaves if the descriptive
shift/ranking diagnostics warrant it.
