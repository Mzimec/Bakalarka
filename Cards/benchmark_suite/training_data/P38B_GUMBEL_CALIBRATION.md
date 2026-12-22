# P38b — Gumbel calibration and atomic root-width sweep

## Motivation and prespecified questions

P38a (80 roots from 20 games, all probes successful) found that full-menu
PUCT agreement with independent 2048-trajectory PUCT references increased
from 62.2% to 70.0% at 128 -> 512 trajectories. Full adaptive Gumbel
(Q20, noise 1, unaligned elimination rounds) declined from 40.6% to 37.5%
and its signed reference Q-gap rose from 0.0230 to 0.0321. Adaptive K
covered 97.7%/100% of actions; coverage alone did not rescue selection.
These are conditional comparisons to a noisy PUCT reference, not win rates.

P38b isolates these potential explanations, at the same frozen policy-value
network and canonical atomic menu:

1. Does lowering the fixed Gumbel logit perturbation improve action agreement,
   signed cross-fitted reference Q-gap and repeatability?
2. Does changing the Q scale change this effect with and without noise?
3. Does world-aware sequential halving improve reference agreement/Q-gap
   by requiring complete cycles of admitted worlds before elimination?
4. Is any benefit explained by changing the affordable arm count, not just
   the number of worlds each retained arm sees?
5. Does a calibrated Gumbel selector respond differently to neural Top-W
   root caps than PUCT? Are caps actually active on enough sampled roots?

No neural training, new leaf evaluator, heuristic, rollout or change in model
format is involved. P38a remains the frozen control. The new native function
has a per-lane RootCalibrationOptions array; it shares the existing search
implementation and preserves the old 32-lane ABI. Its own limit is 128 lanes.

## Phase 1 — calibration

Prespecified 13 cells, all using full canonical atomic menus:

- full PUCT;
- original full Gumbel Q20/noise 1, adaptive K and K16;
- adaptive K Q20 with noise 0, 0.25 or 0.5;
- adaptive K Q10 and Q50 with noise 0 and 1 (four cells);
- world-aware adaptive K Q20 with noise 0 and 1 (two cells);
- full Gumbel Q20/noise 0 with K16.

The fixed K is a maximum, not a requirement. The adapted arm count is the
largest affordable K. World-aware elimination changes the minimum cost of
each halving round by requiring full cycles of the *admitted* world pool, so
it can reduce K at the same budget. All lanes maintain per-arm world cycling;
the difference is whether elimination may occur during a partial cycle.
The final survivor may consume leftover trajectories.

The score used at elimination is log(clean prior) + noise_scale * Gumbel +
Q_scale * empirical_Q. The fixed-scale grid deliberately leaves visit_offset
at zero; visit-scaled Q is a possible separate experiment. Added diagnostics
check the score decomposition, actual decision visit counts, and affordable K.
Report complete_world_arm_fraction over visited arms (including the winner)
and mean_visits_at_elimination in addition to action coverage. These are
work-weighted, not position-weighted measures.

Primary screening metric: signed cross-fitted reference Q-gap, lower is
better, computed only where both actions have sufficient independent
reference visits. Report support, paired differences and repeatability;
agreement and rank correlation are secondary. TV compares visit allocation
distributions whose objectives differ, and is not playing strength.
Use the paired within-budget contrasts and between-budget deltas in
summary.json. Report their game-cluster bootstrap intervals as
exploratory (no multiplicity adjustment); don't select using one noisy metric.

Default uses the P38a root sample and seed. Both candidate streams and both
reference streams are retained: 54 lanes/root, 20,736 requested trajectories
per root, at most 1,658,880 over 80 roots (plus driver work). A typical P38a
run used 942,080 requested trajectories; runtime can increase by roughly
this ratio but depends on menu size and search costs.

Optional --p38a-control checks the original P38a manifest and every
committed report, trace, root sample and all shared lane rows except elapsed
time and new diagnostic columns. With the default design and successful
80 roots, 1,120 archived probe rows (14 lanes/root) should match exactly.
Do not ignore a mismatch; check model/rosters/build/compiler and report it.
Use the original output directory, including games/*.json, not just summary.json.
A checksum of the old manifest is recorded, not the old DLL hash as a
requirement (the new DLL is intentionally different).

## Windows run

Apply after P38a. Use the same frozen teacher model as P38a.

~~~powershell
git apply --check "$HOME/Downloads/p38b-gumbel-calibration-v2.patch"
git apply "$HOME/Downloads/p38b-gumbel-calibration-v2.patch"
cmake -S Cards/native -B p38b-gumbel-calibration-build
cmake --build p38b-gumbel-calibration-build --config Release
ctest --test-dir p38b-gumbel-calibration-build -C Release --output-on-failure
$p38bDll = (Resolve-Path "p38b-gumbel-calibration-build/Release/cards_priority.dll").Path
$env:P38_NATIVE_LIBRARY = $p38bDll
$env:P38_MODEL = $teacher
python -m pytest Cards/benchmark_suite/training_data/test_p38b_gumbel_calibration.py Cards/benchmark_suite/training_data/test_gumbel_full_menu.py -q
~~~

~~~powershell
python Cards/benchmark_suite/training_data/benchmark_p38b_gumbel_calibration.py --library $p38bDll --model $teacher --output Cards/artifacts/fitting/p38b-gumbel-calibration --phase calibration --p38a-control Cards/artifacts/fitting/p38a-gumbel-full-menu --budgets 128 512 --reference-iterations 2048 --worlds 4 --driver-iterations 32 --depth 12 --settlement 8 --games-per-matchup 2 --roots-per-game 4 --wide-roots 2 --stride 8 --seed 3500000000 --jobs 4
~~~

Inspect summary.json before choosing Phase 2 settings. No tuning selection
is performed automatically. The CLI is resumable by game only with an exact
matching manifest; use a different output directory if changing the design.

## Phase 2 — menu sweep (after calibration)

Select and record Gumbel noise, Q scale, K and whether world-aligned rounds
are enabled from Phase 1 before running. The CLI requires explicit noise and
Q scale. Compare two schedulers at each root width 8/16/32/64/full in a fresh
sample. Use a new seed, e.g. 3510000000, and do not pass the P38a control for
newly sampled deals. Prefer a higher independent reference budget if adding
2048 candidate trajectories (e.g. 8192). The settings --noise 0 --q-scale
20 --world-aware below are an example, **not** a selected winner:

~~~powershell
python Cards/benchmark_suite/training_data/benchmark_p38b_gumbel_calibration.py --library $p38bDll --model $teacher --output Cards/artifacts/fitting/p38b-menu-sweep --phase menus --noise 0 --q-scale 20 --world-aware --top-k 0 --caps 8 16 32 64 --budgets 128 512 2048 --reference-iterations 8192 --worlds 4 --driver-iterations 32 --depth 12 --settlement 8 --games-per-matchup 2 --roots-per-game 4 --wide-roots 2 --stride 8 --seed 3510000000 --jobs 4
~~~

Use the per-threshold width-over-W groups to interpret only positions where
each cap binds. Across different cap widths, the same Gumbel RNG seed can
assign draws to different canonical actions because the menu is filtered
before scheduling. Do not treat noise draws as matched per action across
different menus. Full-menu calibration preserves the same action order.

The result will motivate a separate compound-action experiment and a paired
arena on fresh deals, with a frozen network and candidate/reference settings.
P38b is an offline root probe only; arbitrary calibrated settings are not
yet exposed for committed arena play. No conclusion about play strength or
optimal self-play exploration is justified without those tests.
