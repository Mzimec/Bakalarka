# P45 — fewer inference calls and equal-compute search screening

## Motivation and hypotheses (pre-registered before real-teacher P45)

The P44 Windows run (teacher SHA-256
`f606bf5cc6d84ddcb54b021d2795605da34b1387e50f9ee5e3601f5ebc4bcae0`,
4 worlds, 128 total trajectories, depth 12, settlement 8, 10 games/lane)
measured 143.39 prior and 126.98 logical value calls per full search.
Root-only policy reduced that to 1.0 prior and 125.79 value calls, and
increased root throughput by 3.22x (50.09 to 161.16 roots/s).
Same-world value memo was exact in the compared games, hit 28.6% of
value requests and improved wall throughput by 1.17x. Joint memo did
not improve over value-only memo. Internal atomic cap 8 was only 1.02x
faster in total; root-only cap 8 was slower than root-only without cap.
These were self-play screens, not strength results.

1. Combine root-only policy with the exact P44 value-only memo without
   changing the chosen scope's decisions, labels or features.
2. At similar native per-search time, extra trajectories with root-only
   priors may compensate for the loss of interior policy guidance.
3. Reusing the policy forward's value on a new expansion can reduce the
   physical forwards while retaining neural priors at each expanded
   physical menu.
4. Sign-converted values at opponent expansions can differ from a separate
   root-view prediction because the inputs differ. An explicit control
   separates the changed frontier from this viewpoint change.

## Profiles

| Label | Internal policy | Value cache | Frontier |
| --- | --- | --- | --- |
| full | neural | off | original settled |
| full-memo | neural | exact P44 value-only | original settled |
| root-full | non-neural | off | original settled |
| root-memo | non-neural | exact P44 value-only | original settled |
| depth2-memo | neural through transition 2; atomic cap 8 | exact P44 value-only | original settled |
| expansion-no-memo | neural | off | first newly scored internal physical menu |
| expansion | neural | exact P44 value-only | same as above; signed actor value |
| expansion-root-view | neural | exact P44 value-only | same as above; separate root-view value at opponent expansions |

Root priors, bounded macro generation, world admission and world scheduling
are otherwise unchanged. Non-neural interior logits are zero, with existing
compound weighting; this is not pure uniform-macro UCT.
Use suffix `@2x` or `@3x` to multiply the baseline trajectory budget, or
an explicit total (e.g. `root-memo@320`). With 128 and 4 worlds, the
nominal schedules are 32, 64 and 96 trajectories/world respectively
if all four worlds are admitted. The benchmark reports actual work.

## Expansion semantics

Expansion is a local cached-menu event, **not necessarily a globally new
information-set node**. The same canonical tree edges can share statistics
across determinizations while their concrete legal menus remain local.

The new strict macro PUCT option traverses cached priors as before. At the
first internal uncached menu requiring policy inference, it evaluates all
retained atomic actions, builds and stores the compound menu, stops before
selecting any child and backs up that same forward's value over executed
edges only. Forced steps that do not need policy can continue. If there
is no fresh policy menu before the depth/settlement cutoff, the ordinary
root-view value is used. Terminal rewards remain exact.
The existing 8 MiB cached-menu payload limit is retained: inability to
retain an expansion rejects the experimental search rather than silently
repeatedly stopping at the same unretained menu.

The actor-view value uses a plus sign when actor == root observer and a
minus sign otherwise; this is appropriate for the signed two-player
zero-sum outcome convention, but predictions from different private
observations are **not guaranteed equal by sign conversion**.
The root-view control uses the same stopping rule but makes an additional
separate root-view value query for an opponent expansion. This can change
later paths through changed backed-up values.

This changes what is evaluated, sometimes before combat/stack settlement.
It is not a semantics-preserving optimization or a replacement for the
P34 value calibration work. Benchmark before promoting it. The original
mode is untouched by default. Only strict schema-5 mode 4 (arena) or
mode 11 (completed-Q collection with mode-4 search) and cached menus are
supported by the experiment. No Gumbel, external forwards, scoped policy,
joint memo or specialized leaf diagnostics in expansion mode. No changes
to model or shard format. The final value/Q target definitions refer to the
new search behavior when this option is enabled.

A joint prediction counts as one logical prior and one logical value, but
only one physical search forward. The report counts
`neural_priors + neural_values - expansion.joint - memo.hits`
(with verified hits added back in audit runs). It checks that every
expansion trajectory produces exactly one joint, separately evaluated,
cutoff or terminal backup, and enforces the maximum one fresh internal
policy call per trajectory. The completed-Q root value counts separately.
External observer/export-only encoding is not counted as a search forward.

## Build and regression tests (PowerShell)

From repository root, with P44 applied:

```powershell
git apply --check "$HOME/Downloads/p45-search-efficiency.patch"
git apply "$HOME/Downloads/p45-search-efficiency.patch"

cmake -S Cards/native -B p45-search-efficiency-build -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p45-search-efficiency-build --config Release
ctest --test-dir p45-search-efficiency-build -C Release --output-on-failure

$p45Dll = (Resolve-Path "p45-search-efficiency-build/Release/cards_priority.dll").Path
$env:P45_NATIVE_LIBRARY = $p45Dll
$env:P44_NATIVE_LIBRARY = $p45Dll
$env:P43_NATIVE_LIBRARY = $p45Dll
python -m pytest Cards/benchmark_suite/training_data/test_search_efficiency.py Cards/benchmark_suite/training_data/test_policy_scope.py Cards/benchmark_suite/training_data/test_training_reuse.py -q
```

If pytest is not installed, run the three modules with unittest from the
training_data directory instead. Use the same teacher path and rosters
as in P44; the inherited `--rosters` argument supports a JSON mapping
from color to lists of [card name, count] pairs if the Python reference
worktree is not available.

## Stage A — self-play throughput and exact-cache controls

```powershell
$p45 = "Cards/artifacts/fitting/p45-search-efficiency"

python Cards/benchmark_suite/training_data/benchmark_search_efficiency.py `
    --library $p45Dll --model $teacher `
    --output "$p45/screen" --phase screen `
    --worlds 4 --iterations 128 --depth 12 --settlement 8 `
    --games-per-matchup 1 --turn-limit 50 --jobs 4 `
    --precision 2 --reuse 1 --seed 4272000000 --timeout-seconds 1800
```

Default 10 lanes x 10 games. No root noise or temperature sampling.
Exact equality is checked on full vs full-memo, root-full vs root-memo,
and expansion-no-memo vs expansion (same budget and deals), using
the P44 report/root/feature signatures. Other changed searches are
expected to produce different actions. `screen-comparison.json` is a
compact result. `summary.json` retains per-game records.

## Stage B — direct paired arena

Use fresh arena seeds (automatically offset by 10,000,000 from screen).
The opponent is full neural PUCT **with exact value memo**, so the
baseline also benefits from the known safe optimization.
The arena runs homogeneous mirror controls for both configurations.
Within each pair, the deck rosters, starter and deal seed are fixed;
the configurations swap seats.

```powershell
python Cards/benchmark_suite/training_data/benchmark_search_efficiency.py `
    --library $p45Dll --model $teacher `
    --output "$p45/arena" --phase arena `
    --worlds 4 --iterations 128 --depth 12 --settlement 8 `
    --arena-lanes root-memo "root-memo@2x" "root-memo@3x" depth2-memo expansion expansion-root-view `
    --arena-pairs 3 --turn-limit 50 --jobs 4 `
    --precision 2 --reuse 1 --seed 4272000000 --timeout-seconds 3600
```

60 scored-or-capped games + 4 mirrors per lane, 6 lanes by default.
For a shorter first pass, restrict `--arena-lanes` after inspecting
the screen. `arena-comparison.json` is updated after each completed lane.
The parent process kills a stuck worker on timeout or interrupt; completed
lanes and partial arena results remain in summary.json. Use fresh output
paths for retries.

The primary endpoints are physical forwards/root, native mean search
decision time, advances/root and paired score. Unknown capped outcomes
use bounds rather than being declared draws or wins. Budget 256/384 is a
pilot for comparable time based on P44, **not** a hard time control. The
arena shows the measured candidate/opponent average search-time ratio
and flags whether it is between 0.8 and 1.2. Different positions, tree
depths, scheduling and candidate caps affect latency. If none are near
equal cost, rerun with adjusted explicit budgets on fresh seeds.
Compare at equal trajectory count first, then at measured similar time.
An interval overlapping 50% is inconclusive, not proof of equivalence or
noninferiority. Multiple lanes are an exploratory screen: follow any
apparent winner with a preregistered fresh-seed confirmation.

## Local validation

The native shared library was compiled with GCC 14.2, C++20, Release
optimization, AVX2 mixed32 and projection reuse on Linux (manual build,
CMake unavailable in this container). Native priority regression program
passed. Python unittest: five tests passed covering P43/P44 regression
and P45 counting, invalid configuration rejection, exact memo verification,
opponent-view control, restored full parity at FP64 and mixed precision.
A synthetic schema-5 H32 fixture with all ten matchups ran the screen
and five paired arena lanes with mirror controls at 32/96 trajectories
and 12-turn caps. These smoke games do not establish strength or
production performance; real teacher and Windows build not tested here.

## P45a — inference accounting on the full search population

A P45 Windows teacher run completed the `root-memo@3x` games but
failed the final equality between memo requests and logical separate
values. The old script compared model-wide memo counters with a
training-history observer that only emits roots with more than one
resulting canonical action. A search that started with multiple atomic
choices can have one canonical compound action; its inference still
counts even though its training root is not exported. The match caps
themselves are not an error. The exact counts for that failed lane were
not saved by P45, so rerun to confirm the cause in that cohort.

P45a adds opt-in native aggregate search totals, with the same scope as
the match report. They independently verify search counts, trajectories,
no heuristic fallback and the exact memo accounting; the arena also
compares them to its all-decision observer. Collection records both
training roots and `unobserved_searches`, and both logical counters for
unobserved searches. The underlying search, model, memo and training
observer behavior remains unchanged. It writes partial per-game results
during collection, raw counters before summary validation, and a
comparison file after each completed lane. Earlier completed P45 lanes
are still in the original summary. Keep that file; don't overwrite it.

Apply on top of P45 (new DLL required):

```powershell
git apply --check "$HOME/Downloads/p45a-search-accounting.patch"
git apply "$HOME/Downloads/p45a-search-accounting.patch"
cmake --build p45-search-efficiency-build --config Release
ctest --test-dir p45-search-efficiency-build -C Release --output-on-failure

$p45Dll = (Resolve-Path "p45-search-efficiency-build/Release/cards_priority.dll").Path
$env:P45_NATIVE_LIBRARY = $p45Dll
$env:P44_NATIVE_LIBRARY = $p45Dll
$env:P43_NATIVE_LIBRARY = $p45Dll
python -m pytest Cards/benchmark_suite/training_data/test_search_efficiency.py Cards/benchmark_suite/training_data/test_policy_scope.py Cards/benchmark_suite/training_data/test_training_reuse.py -q
```

Retry only the failed and remaining lanes, with a fresh full baseline
for same-binary timing. This does not merge results from different
DLL versions. For a strict all-lane comparison rerun with the
default full lane list instead.

```powershell
$p45 = "Cards/artifacts/fitting/p45-search-efficiency"
python Cards/benchmark_suite/training_data/benchmark_search_efficiency.py `
    --library $p45Dll --model $teacher `
    --output "$p45/screen-p45a" --phase screen `
    --worlds 4 --iterations 128 --depth 12 --settlement 8 `
    --games-per-matchup 1 --turn-limit 50 --jobs 4 `
    --precision 2 --reuse 1 --seed 4272000000 `
    --screen-lanes full "root-memo@3x" depth2-memo expansion-no-memo expansion expansion-root-view `
    --timeout-seconds 1800
```

Local test: GCC Release shared-library build with the same flags as P45;
six unittest tests pass, including the omitted-root accounting regression
with synthetic counters (strict rejection if a fully observed root
population disagrees). Synthetic H32 all-ten-matchup short-cap screen
and four arena lanes completed with matching mirror controls. Actual
Windows teacher result remains to be verified.
