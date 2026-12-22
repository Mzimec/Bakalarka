# P44 — policy scope and exact value reuse

## Hypotheses declared before the teacher run

1. Some value-only forwards repeat an identical neural input; exact reuse reduces
   physical forwards without changing actions, training targets or exported rows.
2. Policy scoring only at the root may reduce search time relative to full
   policy PUCT. The final **neural value** remains active in all variants.
3. Independent internal atomic candidate caps may reduce both inference input
   size and macro enumeration. An arena is necessary because both cap and scope
   can change decisions and game lengths.

These are two changes to the existing strict schema-5 neural macro PUCT
(mode 4 arena, mode 11 completed-Q collection), not an implementation of Playmat.
Root Gumbel semantics, if used by the underlying search, are not changed here.

## Profiles

| Profile | Policy in interior | Optional atomic cap | Value memo |
| --- | --- | --- | --- |
| full | all | existing menu | off |
| value-memo | all | existing menu | value-only |
| joint-memo | all | existing menu | value-only + same-input policy result |
| internal-8 / internal-16 | all | 8 / 16 | off |
| depth2-8 | through transition 2 | 8 | off |
| root-full | none | existing menu | off |
| root-8 / root-16 | none | 8 / 16 | off |

The root keeps the existing candidate generation, prior and search budget.
After the requested scope, retained atomic logits are zero, not heuristic
scores. Existing compound generation/weighting remains active, so this is not
pure uniform-macro UCT. Depth counts simulator transitions, including forced
moves; it is not the number of branching nodes. Caps apply before scoring to
atomic candidates, preserve required pass/combat components, and can overflow
when legality requires it. They do not guarantee a maximum macro-menu width.

Memo slots are local to a search, bound to the same sampled world, exact state
fields, viewer, deck profiles, and public history/knowledge. They do not share
across independently sampled worlds. The budget is 64 slots, at most 4 MiB of
dynamic-field payload; collisions evict entries. Policy-derived values are
used only for the same observer and input. Post-action settlement stays exactly
where it was. No change to training-format/target definitions. The memo does
not cache full policy logits; the existing menu cache already retains priors.
It is intentionally disabled for diagnostic forwards/hooks that require actual
embeddings/payloads. Verification recomputes every hit and requires bitwise
equality. Scope/memo are opt-in and may be configured only while the model is
quiescent. Neither is enabled for normal model loads.

## Build and tests (PowerShell)

From repository root, on top of P43:

```powershell
git apply --check "$HOME/Downloads/p44-policy-scope.patch"
git apply "$HOME/Downloads/p44-policy-scope.patch"

cmake -S Cards/native -B p44-policy-scope-build -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p44-policy-scope-build --config Release
ctest --test-dir p44-policy-scope-build -C Release --output-on-failure

$p44Dll = (Resolve-Path "p44-policy-scope-build/Release/cards_priority.dll").Path
$env:P44_NATIVE_LIBRARY = $p44Dll
$env:P43_NATIVE_LIBRARY = $p44Dll
python -m pytest Cards/benchmark_suite/training_data/test_policy_scope.py Cards/benchmark_suite/training_data/test_training_reuse.py -q
```

Level 1 explicitly selects P41 projection reuse because P43 did not establish
a speed advantage from adding P42 feature reuse. The existing opt-in CMake
default remains level 2 for compatibility. To re-run P43's configuration
benchmark on the level-1 build, use its `--allow-nondefault` or build level 2.

## Stage A — screen whole-game self-play

Use the same H32 schema-5 teacher as the previous experiments. If your shell
does not define `$teacher`, set it to the teacher model path first.

```powershell
python Cards/benchmark_suite/training_data/benchmark_policy_scope.py `
  --library $p44Dll `
  --model $teacher `
  --output Cards/artifacts/fitting/p44-policy-scope `
  --worlds 4 --iterations 128 --depth 12 --settlement 8 `
  --games-per-matchup 1 --turn-limit 50 --jobs 4 `
  --precision 2 --reuse 1 --timeout-seconds 1800 `
  --phase screen
```

Seven default timed lanes, 10 games per lane and 10 extra verification games.
Identical seeds and budgets, no root noise, no temperature sampling.
Memo lanes must match native reports, root/label and exported-feature
digests exactly. Verified memo must actually exercise hits. In scope lanes
different trajectories and training targets are expected.
Compare wall time, completed and attempted games/min, roots/s, policy/value
calls per root, and memo hits. Value counts are logical; physical calls in
memo lanes subtract hits from the memo's exact request count. Scope overhead
and game length both influence throughput. Counts are search-only, not a
profile of all native model calls. The timing includes the strict collection
observer, not writing data shards or training. Measurement is one screening
run, not a statistical guarantee.

## Stage B — paired arena with fresh seeds

Choose a candidate *after* examining Stage A; root-8 is only an example:

```powershell
python Cards/benchmark_suite/training_data/benchmark_policy_scope.py `
  --library $p44Dll `
  --model $teacher `
  --output Cards/artifacts/fitting/p44-root8-arena `
  --phase arena --candidate root-8 `
  --worlds 4 --iterations 128 --candidate-iterations 128 `
  --depth 12 --settlement 8 --turn-limit 50 `
  --arena-pairs 3 --jobs 4 --timeout-seconds 3600
```

Same weights in independent model handles. 60 paired arena games, plus
homogeneous mirror controls for both configurations. Decks, starter and deal
seed are fixed in a pair; only the assigned configuration swaps. Report
capped-game bounds, complete-pair intervals, and per-search CPU-facing wall
time. Do not select solely on raw wins, incomplete pairs, or capped games.
Only equal iterations are tested by default. A separate fresh run can increase
candidate iterations (using its measured per-search time as a pilot estimate).
Do not call this exact equal-time search: latency varies with state and there
is no hard clock in this benchmark.

The script kills its worker on timeout or interrupt and leaves a summary of
completed lanes and current progress. Always use a new output directory.

## Local validation

Native C++ library compiled with AVX2 and mixed mode 2 on Linux; Python
unittest exercises FP64 and mixed mode, exact memo hit verification, root-only
policy counts, restores full-scope parity and checks invalid settings.
A synthetic fixture smoke covers all ten matchups, collection lanes, and the
paired arena/mirror controls. The tiny fixture, short turn caps, host and
model are not representative of the real teacher; no playing-strength claim
or production speed estimate is made until the Windows teacher run.
