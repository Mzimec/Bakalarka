# P37c — World allocation arena

## Research question and design

P37b compared 4, 8, 16, 32 and 64 requested worlds at a fixed 512 total
trajectories. At 64 worlds the visit-policy distribution was nearer the
independent reference, but the four-world baseline had the smaller signed
Q gap. This experiment asks whether 64 worlds actually improve playing
strength, rather than only improving offline agreement.

- Candidate: UCT-uniform-mana, 512 trajectories, 64 requested worlds.
- Opponent: the same search backend, 512 trajectories, four requested worlds.
- Both use depth 12, settlement eight, closed lists, no model and no clock.
  The original terminal-only uniform rollouts and rule-valid payment
  solver are unchanged. No heuristic or neural evaluation is added.
- Default 5 pairs per matchup, all ten matchups: 50 pairs / 100 games.
- Within each pair, the two physical seat rosters, game/deal seed and starting
  seat are identical. Only the candidate and opponent configurations swap.
  There is no assumption that future trajectories remain matched after actions
  diverge. Starter alternates across pairs.
- Seeds start at 3300000000, disjoint from the P37/P37b calibration schedule
  at 3200000000. Mirror controls use seed +1000000. Run one homogeneous
  four-world mirror pair and one homogeneous 64-world mirror pair before
  the main arena. Their physical action hashes and report/work counters
  must match when the role labels are swapped. Controls are not included
  in the main score. They may end at a cap; a cap is not a draw or win.
- Compare at equal total trajectories per searched decision, not equal
  clock time. The native decision callback verifies this budget and checks
  absence of heuristic and neural priors/values. Log per-role decisions,
  searches, trajectories, advances, history sampling work and pre-move
  elapsed time. The latter is not pure search kernel time. Actual playing
  positions can differ between agents; use P37b for controlled timing.
- The history sample count in this ABI is not the total number of admitted
  hidden-world slots. P37b already measured actual admitted pool sizes.

## Censoring and screening rule

Terminal win/loss/draw contributes 1/0/0.5 points for W64. Turn and decision
limits remain unknown, not draws or material adjudications.

Report outcomes by matchup and starter role, completed-pair mean (conditional
on both games finishing), paired win/loss/tie counts, and all-game score
bounds. The lower bound gives every capped W64 game zero and the upper bound
gives it one; both include every scheduled game. Resample whole pairs within
matchup for 95% bootstrap intervals on completed-pair score and both bound
endpoints separately. The bound intervals are not a simultaneous confidence
interval. A stratum with very few samples has limited information; this is
an exploratory screen, not proof of equivalence or an optimal allocation.

Declared before the run: only promote W64 if the lower endpoint's bootstrap
interval is entirely above 0.5, or favor W4 with positive evidence if the
upper endpoint's interval is entirely below 0.5. Require all ten matchups
and at least three scheduled pairs each before making either decision.
Otherwise retain W4 as the practical default (lower P37b Q gap/time), not as
a claim that W4 plays better. If too many games are capped, do not manufacture
winners; an independently scheduled extension or a larger turn cap can be
considered if the teacher choice warrants another experiment. Compare
per-search cost separately before committing to a large collection.

## Usage (PowerShell)

This patch is Python-only and uses the existing P37b DLL. No native rebuild.

```powershell
$p37bDll = (Resolve-Path "p37b-world-allocation-build/Release/cards_priority.dll").Path
$env:P37C_NATIVE_LIBRARY = $p37bDll
python -m pytest Cards/benchmark_suite/training_data/test_uct_world_arena.py -q
```

Smoke: two allocation mirror pairs and one actual pair; use a small budget.

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_arena.py `
  --library $p37bDll --output Cards/artifacts/fitting/p37c-smoke `
  --matchup white/red --pairs-per-matchup 1 --mirror-pairs 1 `
  --budget 64 --opponent-worlds 4 --candidate-worlds 16 --jobs 2
```

Main: 100 games and four prerequisite mirror games, using new seeds.

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_arena.py `
  --library $p37bDll --output Cards/artifacts/fitting/p37c-world-arena `
  --pairs-per-matchup 5 --mirror-pairs 1 `
  --budget 512 --opponent-worlds 4 --candidate-worlds 64 `
  --depth 12 --settlement 8 --turn-limit 50 --decision-limit 8000 `
  --seed 3300000000 --jobs 4
```

Full games at 512 trajectories per search can take substantially longer than
the previous root probes; each completed game is saved atomically, and the same
invocation resumes interrupted work. Use a new output directory if any
experiment settings, source hashes or DLL change. Optional roster JSON follows
the P37 format. Outputs: `manifest.json`, `controls.json`, `summary.json` and
`games/<lane>/*.json`. No checkpoint or model required.
