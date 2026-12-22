# P43: production inference reuse

P41 mode 2 (entity/relation/requirement projections) and P42 mode 2
(live graph + normalized node features) are enabled together for schema-5
models loaded by an explicitly configured native build. No change to network
weights, search candidates, rollout budgets or training target definitions.
The caches remain workspace-local. Global diagnostic counters and independent
reference verification are disabled in production mode.

## Build and regression (PowerShell)

```powershell
cmake -S Cards/native -B p43-training-reuse-build `
  -DCARDS_INFERENCE_AVX2=ON `
  -DCARDS_INFERENCE_MIXED_MODE=2 `
  -DCARDS_INFERENCE_REUSE=ON
cmake --build p43-training-reuse-build --config Release
ctest --test-dir p43-training-reuse-build -C Release --output-on-failure
$p43Dll = (Resolve-Path "p43-training-reuse-build/Release/cards_priority.dll").Path
$env:P43_NATIVE_LIBRARY = $p43Dll
python -m pytest Cards/benchmark_suite/training_data/test_training_reuse.py -q
python Cards/benchmark_suite/training_data/benchmark_training_reuse.py `
  --library $p43Dll --model $teacher `
  --output Cards/artifacts/fitting/p43-training-reuse `
  --precision 2 --mode 11 --worlds 4 --iterations 128 --depth 12 --settlement 8 `
  --games-per-matchup 2 --turn-limit 100 --decision-limit 8000 --jobs 4 `
  --export-stride 8 --verify-boards 512 --timeout-seconds 900
```

All ten matchups are included by default. The script runs identical game specs
in three uninstrumented lanes (uncached, P41, P41+P42), then independently
verifies the combined mode on actual cache hits. It checks the default
model-load profile before modifying it. Mode 4 tests visit-target collection;
mode 11 tests Completed Q. Optional nonzero exploration is reproduced across
lanes. A separate diagnostic run provides hit rates and verification counts,
not production timing. Capped games are recorded as caps, not wins; the
throughput of completed games is also reported. Timeout/interrupt leaves a
partial summary and exits nonzero. Use a fresh output directory for each run.

The regression hashes all roots exposed by the native training callback,
including row order, action choice, visits/Q, Completed Q distribution,
public history/context and sampled dense feature exports. It compares final
native reports (including work counts). It does not claim full atomic-action
trace equality, since some non-search decisions are not exposed by this
callback. Timings include Python observer hashing and sampled feature export,
but not the full Python reservoir, shard creation or optimization loop.

## Use for collection

Point the existing train_native.py collect command at `--library $p43Dll`.
All model handles in each process obtain the chosen defaults without Python
worker changes. Inference reuse is independent of precision; for FP64 use
`-DCARDS_INFERENCE_MIXED_MODE=0` and benchmark with `--precision 0`.
Precision 2 is an explicit H32 optimization and is not bitwise identical to
FP64; only the cache comparisons at the same precision are exact.

Use a new collection output directory: the existing dataset provenance
includes the DLL hash. Do not mix or resume old shards under a different
native binary by bypassing that check. Legacy model schemas keep their
previous behavior. Use a separate build with
`-DCARDS_INFERENCE_REUSE=OFF` for external GPU/replay experiments, which cannot
use these caches simultaneously. Reference builds leave reuse off by default.

No strength or training-improvement claim is made by this experiment. Promote
the optimized build only if all regression checks pass and timing improves on
the target machine. The original P41 and P42 diagnostics remain available.
