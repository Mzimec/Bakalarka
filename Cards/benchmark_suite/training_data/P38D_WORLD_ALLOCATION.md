# P38d — Calibrated Gumbel / PUCT world allocation

## Question

P38c found strong evidence for Gumbel over equal-budget PUCT at 128
trajectories and four requested worlds (42 wins, 16 losses, 2 caps), but
not at 512 or 2048 trajectories. Holding worlds fixed confounded total
budget with trajectories per requested world. P38d crosses both factors
rather than changing only one diagonal. Candidate is still the frozen
P38b/P38c Gumbel configuration (noise=0, Q scale=50, adaptive affordable
K, unaligned world rounds); no retuning or training is done in this patch.

| Total trajectories per searched root | 4 requested worlds | 16 requested worlds | 64 requested worlds |
|---|---:|---:|---:|
| 128 | 32 | 8 | 2 |
| 512 | 128 | 32 | 8 |
| 2048 | 512 | 128 | 32 |

The values are *nominal* trajectories per world. ISMCTS uses a shared
information-set tree. The world count is the requested pool size, not the
number of separate trees, independent trials, or necessarily distinct
hidden states.

### Prespecified contrasts

1. **Fixed budget:** effect of 4/16/64 requested worlds on Gumbel's
   relative score against PUCT.
2. **Fixed world count:** effect of increasing total budget on the same
   relative score.
3. **Fixed nominal ratio 32:** compare 128/4, 512/16, 2048/64. Also report
   the two supported comparisons at ratios 8 and 128.
4. **Interaction:** difference of the 4-to-64-world relative-score effect
   between the 128 and 2048 trajectory budgets.

If the relative advantage persists on the constant-ratio diagonal, this
is consistent with an allocation effect, but is not sufficient to prove
that a ratio alone governs performance. The grid also varies total
compute, available world diversity and how the algorithms sample arms.
We do not measure either algorithm's absolute strength at different
budgets against a common fixed opponent in this experiment.

### Controls

- Same frozen teacher and full canonical atomic menus as P38c; cache
  menus, strict neural inference, closed lists, depth 12, settlement 8.
- 3 paired deals for each of the ten starter deck matchups per cell
  (30 pairs / 60 arena games), plus one homogeneous mirrored pair per
  selector (4 control games/cell). Fixed physical deck rosters, starter,
  deal seed, and seat-specific search streams within each pair; swap
  algorithms only. All nine cells share the same fresh deal schedule,
  with arena seed 3530000000 and control seed 3531000000.
- The opening uses PUCT with **128 trajectories and 4 requested worlds
  in every cell**, independent of the post-pregame world factor.
  Exact physical opening traces, non-timing work and world-exposure
  counters must agree across algorithms, role swaps and cells.
- Full grid is 540 scored games + 36 controls. The default order starts
  with the three constant-ratio cells. Run them first if time is limited,
  then continue the remainder using the same output directory.

### Additional native telemetry

The old match APIs and observer layout are unchanged. The new
`cards_play_calibrated_world_match` entry point accepts a fixed opening
world count and outputs separate phase/seat world-work totals:

- Requested vs admitted world slots, and slots actually traversed by
  trajectories; fraction of searches with a partial admitted pool
  (history sampling can return fewer than requested) or unvisited slots.
- Trajectories per admitted/visited slot (pooled ratios over searches);
  mean minimum and maximum per-world loads (including zero-load slots).
- For Gumbel, fraction of menu actions admitted to sequential halving,
  fraction of admitted-world slots seen by those actions at their
  elimination/selection snapshot, and fraction of fully exposed arms.
  Also report coverage of the selected arm at its decision snapshot.
  Gumbel's later remaining winner visits do not change this snapshot.
  PUCT rotates through the pool at the trajectory level, but there is no
  equivalent sequential-halving decision snapshot for individual PUCT
  arms. Its Gumbel-specific fields are intentionally null in summaries.
- P38c wall-time and root coverage counters remain, with time spent on
  the new instrumentation included. In-game timing is not a controlled
  fixed-position throughput benchmark.

In particular, an arm evaluated fewer times than the admitted world
count sees only a prefix of that pool in the current Gumbel scheduler.
High menu coverage does not imply high world coverage per arm. If this
becomes material, world-aligned rounds (already available in search)
would be a separate follow-up with their own K/compute tradeoff, not a
change made during the primary grid.

### Evaluation and bounds

Per-cell paired outcomes use the P38c methodology. For every planned
contrast, pair scores are matched by physical deal across cells, not
compared as independent samples. Report the signed difference with
conservative lower and upper bounds for caps, and bootstrap whole pairs
within matchup for each bound. Positive delta favors Gumbel relatively
more in the positive-weight cell(s). The completed-pair delta uses only
pairs fully resolved in every involved cell and is conditional on this
subset. A cap is unknown, not a draw or an awarded win. The contrast
intervals are exploratory and not adjusted for multiple comparisons or
simultaneous bound coverage. This is a screening experiment, not a
proof of equivalence or a model-promotion test. Strict inference errors
or accounting failures invalidate the affected run.

## Windows commands

Apply after the P38c patch. Keep the P38c teacher ($teacher, verified
SHA-256 f606bf5cc6d84ddcb54b021d2795605da34b1387e50f9ee5e3601f5ebc4bcae0)
and roster source. Build a new DLL because native telemetry is new.

```powershell
cmake -S Cards/native -B p38d-world-allocation-build
cmake --build p38d-world-allocation-build --config Release
ctest --test-dir p38d-world-allocation-build -C Release --output-on-failure

$p38dDll = (Resolve-Path "p38d-world-allocation-build/Release/cards_priority.dll").Path
$env:P38D_NATIVE_LIBRARY = $p38dDll
$env:P38C_NATIVE_LIBRARY = $p38dDll
$env:P38_MODEL = $teacher
python -m pytest Cards/benchmark_suite/training_data/test_p38d_world_allocation.py Cards/benchmark_suite/training_data/test_p38c_root_arena.py -q

python Cards/benchmark_suite/training_data/benchmark_p38d_world_allocation.py `
    --library $p38dDll `
    --model $teacher `
    --output Cards/artifacts/fitting/p38d-world-allocation `
    --cells b128-w4 b512-w16 b2048-w64 `
    --pairs-per-matchup 3 `
    --mirror-pairs 1 `
    --opening-iterations 128 `
    --opening-worlds 4 `
    --depth 12 `
    --settlement 8 `
    --seed 3530000000 `
    --jobs 4
```

Remove the `--cells` line to run all nine cells. Existing successful game
records with matching manifests are reused (including previous completed
cells if you explicitly select only new cells), preserving the same
physical pairs. Aggregate summary.json is saved after each completed
cell; individual cells have their own manifests, controls, games and
summary.json. Seeds, model/library/script hashes, rosters and all
experimental settings must match when resuming. Use a fresh output
directory if changing them. Do not mix earlier P38c games into this
matrix: they have a different schedule and no new world telemetry.
