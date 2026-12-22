# P38c — Paired calibrated Gumbel / PUCT arena

## Question and hypotheses

P38a/b calibrated the root selector on fixed positions, using high-budget
PUCT agreement and reference-Q differences as diagnostics. These do not
establish actual playing strength. Test the frozen P38b choice on fresh
paired games before choosing a self-play search algorithm.

Primary comparison: at each identical trajectory budget, compare calibrated
Gumbel against full atomic PUCT. Secondary comparison: can tuned Gumbel at
128 trajectories compete against PUCT at 512, and at what measured cost?

| Lane | Gumbel trajectories | PUCT trajectories |
|---|---:|---:|
| equal128 | 128 | 128 |
| equal512 | 512 | 512 |
| equal2048 | 2048 | 2048 |
| cross128-512 | 128 | 512 |

All lanes use full canonical atomic action menus (root and internal),
the same frozen schema-5 policy-value model, 4 history-sampled worlds,
depth 12, settlement 8, menu caching, and no open lists. Gumbel uses
adaptive affordable top-K (top_k=0), noise scale 0, Q scale 50, and
non-world-aligned rounds. The native match API changes only the
post-pregame selector and, in the cross lane, the trajectory budget.
Both players use full PUCT with 128 trajectories at every searched
pregame decision, including mulligans. All neural paths are strict.

## Design

- 3 paired deals per matchup, all ten starter-deck matchups by default,
  30 pairs / 60 arena games per lane. This is a screening sample, not
  a precise equivalence trial. In each pair, the physical rosters,
  starter and deal seed remain fixed, and the algorithm roles swap.
- Fresh default arena seed 3520000000; controls use 3521000000. All
  lanes share scheduled deals, so comparisons across lanes are correlated.
- One homogeneous mirrored pair per configuration per lane (4 control
  games per lane). Exact physical action traces and non-timing reports
  must match. Also check common opening traces and work across both
  role-swapped games in every arena pair and across mirror configurations.
- Track decision/search/trajectory/advance counts, strict neural inference
  and fallback counters, aggregate post-pregame root coverage, and time
  per searched post-pregame decision separately from the opening. The time
  includes native pre-move work, not just the root selection kernel.
- Terminal wins and losses are the observed outcomes. Turn/decision-cap
  outcomes are unknown; report all-game bounds and the completed-pair
  conditional mean with matchup-stratified pair bootstrap intervals.
  An aborted or unsupported strict match must never be scored.
- Evaluate the primary equal-budget lanes separately. Within each lane,
  require conservative score-bound uncertainty to exclude 0.5 before
  calling a direction supported in the screening. Intervals are
  exploratory, not multiplicity-adjusted or simultaneous; use independent
  larger confirmation before promotion. Equal trajectories are not
  necessarily equal wall-clock. The asymmetric lane is a strength/cost
  comparison, not an equal-compute claim or a formal non-inferiority test.
  No automatic promotion.

## Run (Windows PowerShell, from repository root)

Use the same teacher file as P38b, identified by SHA-256
`f606bf5cc6d84ddcb54b021d2795605da34b1387e50f9ee5e3601f5ebc4bcae0`.
Use the same roster source as P38b (default Python reference worktree,
or explicitly provide the same `--rosters` JSON).

```powershell
cmake -S Cards/native -B p38c-calibrated-root-arena-build
cmake --build p38c-calibrated-root-arena-build --config Release
ctest --test-dir p38c-calibrated-root-arena-build -C Release --output-on-failure

$p38cDll = (Resolve-Path "p38c-calibrated-root-arena-build/Release/cards_priority.dll").Path
$env:P38C_NATIVE_LIBRARY = $p38cDll
$env:P38_NATIVE_LIBRARY = $p38cDll
$env:P38_MODEL = $teacher
python -m pytest Cards/benchmark_suite/training_data/test_p38c_root_arena.py -q

python Cards/benchmark_suite/training_data/benchmark_p38c_root_arena.py `
    --library $p38cDll `
    --model $teacher `
    --output Cards/artifacts/fitting/p38c-root-arena `
    --lanes equal128 equal512 equal2048 cross128-512 `
    --pairs-per-matchup 3 `
    --mirror-pairs 1 `
    --worlds 4 `
    --opening-iterations 128 `
    --depth 12 `
    --settlement 8 `
    --seed 3520000000 `
    --jobs 4
```

All four lanes schedule 240 arena games plus 16 homogeneous control
games, potentially expensive at 2048 trajectories. Start with
`--lanes equal128` if desired; the all-lane command then reuses completed
games with matching manifests. Each lane maintains its own manifest,
controls.json, individual game records and summary.json. The top-level
summary.json contains the completed lanes selected in the current
invocation. Failed games have separate failure records; rerun does not
reuse them as successful games. Changing model, library, code, rosters or
experimental settings requires a fresh output directory.
