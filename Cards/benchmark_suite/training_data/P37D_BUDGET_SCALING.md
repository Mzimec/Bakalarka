# P37d — crossed UCT budget/world allocation

## Predeclared experimental questions

P37c's 512/64 versus 512/4 arena was inconclusive; it did not establish
equivalence or rule out a benefit from wider belief sampling at higher budgets.
This experiment tests the following hypotheses before any new training:

1. At a fixed world count, increasing trajectories improves independent
   reference action agreement and policy/ranking quality.
2. The benefit of increasing world count depends on total trajectory budget.
   At 512/64 only eight trajectories per requested world are available on
   average, versus 64 at 4096/64.
3. Improvements in the root-probe quality/compute tradeoff translate to
   independent head-to-head playing strength (separate follow-up arena).

Use the same non-neural, uniform UCT + random terminal-rollout backend as
P37a–c; the existing mana handling and action generation are unchanged.
No heuristic or network change is introduced. Depth 12, settlement 8,
closed lists, limits 50 turns / 8000 decisions. Depth 16 is a separate
experiment, not pooled into the depth-12 comparison.

## Design

| Total trajectories per search | 4 worlds | 16 worlds | 64 worlds |
| --- | ---: | ---: | ---: |
| 512 | 128 | 32 | 8 |
| 2048 | 512 | 128 | 32 |
| 4096 | 1024 | 256 | 64 |

Cells show nominal trajectories/requested world, not a guarantee of
equal allocation or unique determinizations. Two candidate streams
(0/1) per cell; same stream across cells, but not necessarily nested
world samples. Two independent 8192/64 reference streams (2/3);
each predicts an action and the other evaluates it. These are noisy
references, not an optimal-policy oracle. Reference repeatability measures
how much the reference estimates disagree themselves.

With two driver games per matchup, three sampled roots per game, at most
60 live roots and 20 labels per root: 56,320 probe trajectories/root,
3,379,200 total plus driver work. Expensive but isolated from training.
Checkpoint individual game results. Exact P37b audit optional: it
requires the same P37b DLL, full driver settings, references and saved
raw game files. It recomputes labels for 512 and both references; the
driver trace, native report and all non-timing label statistics must match.

Run from repository root in PowerShell (reuse P37b DLL; no C++ rebuild):

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_budget_scaling.py `
    --library $p37bDll `
    --output Cards/artifacts/fitting/p37d-budget-scaling `
    --budgets 512 2048 4096 `
    --world-counts 4 16 64 `
    --reference-iterations 8192 `
    --reference-worlds 64 `
    --driver-iterations 32 `
    --driver-worlds 4 `
    --games-per-matchup 2 `
    --roots-per-game 3 `
    --stride 8 `
    --depth 12 `
    --settlement 8 `
    --seed 3200000000 `
    --jobs 4 `
    --p37b-control Cards/artifacts/fitting/p37b-world-allocation
```

Omit the last option if the old raw artifacts are unavailable. Use a new
output directory when changing an option or DLL. The 8192 reference can
be raised for a later study, but exact P37b audit then requires matching
reference settings and cannot be used with the current archive.

## Interpretation and selection

Inspect the number of informative roots and reference repeatability before
interpreting the cells. Primary diagnostics: signed independent-reference
Q gap and union policy total variation (lower preferred). Secondary:
selected-action agreement, pairwise rank agreement (higher preferred),
menu overlap, Q support, self-repeatability, advances, elapsed time,
admitted worlds, history coverage and capped rollout fraction. A more
negative signed gap is evidence only relative to the noisy comparator.
Missing Q and rank statistics are not treated as zeros. Contrasts pair
seed/reference directions with common metric support; different ranked
action pairs can still contribute to each direction. Root means are
clustered by driver game and stratified by matchup. Intervals are
exploratory, not corrected for multiple comparisons, and stage subsets
can have very few games.

The summary reports:
- absolute per-cell and reference metrics;
- within-budget world-count contrasts against 4 worlds;
- within-world budget contrasts against 512 trajectories;
- all cells against 512/4;
- factorial interaction (high/wide - high/narrow) - (low/wide - low/narrow)
  on the same supported directions across all four cells;
- per-stage metrics and measured work/cost.

For example, the interaction is negative for union policy TV if widening
worlds decreases TV more at the higher budget than at 512. Do not select
from a single metric or singleton confidence interval. Shortlist
configurations with good supported Q/TV, rank, and cost; inspect reference
noise; then use new paired arena games. This probe cannot establish
win-rate improvement by itself.

## Optional arena after the probe

The existing P37c arena now takes independent per-seat trajectory budgets.
The original shared --budget option remains valid; output identity version
changes, so use a **new output directory** (do not resume a P37c output).

Equal trajectory comparison isolates world allocation at larger budget:

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_arena.py `
    --library $p37bDll `
    --output Cards/artifacts/fitting/p37d-arena-equal-budget `
    --candidate-worlds 64 --opponent-worlds 4 `
    --budget 4096 --depth 12 --settlement 8 `
    --pairs-per-matchup 3 --mirror-pairs 1 `
    --seed 3400000000 --jobs 4
```

Different trajectory comparison measures strength vs the old cheaper
default, not equal-compute efficiency:

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_arena.py `
    --library $p37bDll `
    --output Cards/artifacts/fitting/p37d-arena-vs-default `
    --candidate-worlds 64 --opponent-worlds 4 `
    --candidate-budget 4096 --opponent-budget 512 `
    --depth 12 --settlement 8 `
    --pairs-per-matchup 3 --mirror-pairs 1 `
    --seed 3400000000 --jobs 4
```

The two examples intentionally use the same held-out arena deals across
comparisons; do not aggregate their outcomes as independent samples.
Change the selected cells after inspecting probe results. A 3-pair per
matchup arena is screening, not high-powered confirmation, and at 4096
trajectories may take substantially longer than P37c. Only run one
after shortlist selection. Mirror controls use homogeneous settings
per allocation, including trajectory budgets. Paired outcomes, both
cap-score bounds and search costs are recorded as in P37c.

## Tests

```powershell
$env:P37D_NATIVE_LIBRARY = $p37bDll
$env:P37C_NATIVE_LIBRARY = $p37bDll
$env:P37B_NATIVE_LIBRARY = $p37bDll
$env:P37_NATIVE_LIBRARY = $p37bDll
python -m pytest Cards/benchmark_suite/training_data/test_uct_budget_scaling.py Cards/benchmark_suite/training_data/test_uct_world_arena.py Cards/benchmark_suite/training_data/test_uct_world_allocation.py Cards/benchmark_suite/training_data/test_bootstrap_teacher.py -q
```

P37d changes only Python benchmark and test code; it depends on the
existing P37b world-probe native ABI and P37c arena.
