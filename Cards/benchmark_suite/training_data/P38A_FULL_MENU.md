# P38a — full atomic menu and budget-adaptive Gumbel

## Recovered pre-training experimental plan (2026-12-18)

- P37a: non-neural UCT teacher with uniform selection and random terminal rollouts.
- P37b–c: world allocation at 512 trajectories; 64 worlds versus 4 did not
  demonstrate improved playing strength (46 wins, 51 losses, 3 capped).
- P37d: crossed budgets 512/2048/4096 and 4/16/64 worlds, depth 12,
  two independent 8192/64 references, optional independent arena at higher budgets.
  P37d's full report has not yet been reviewed. Do not select a new UCT default
  on the basis of P37c alone; depth 16 should be a separate follow-up.
- P38a: isolate Gumbel root scheduling on full canonical atomic menus.
- P38b: candidate-width ablation, starting with the root-only neural prefilter
  in this patch; separately study compound (macro) combat/payment generation.
- P38c: independent paired arenas of PUCT and Gumbel at selected widths
  and trajectory budgets (new deals, matched models, capped outcomes unassigned).
- P39: uniform versus learned belief; public-state, public-history, constrained
  sampling, decision-aware and uniform/learned mixtures; assess calibration
  and downstream playing quality.
- P40: broaden the supported original experimental card pool, compare
  semantic representations across pool sizes, and test held-out cards/decks.
- Then large-scale self-play and generation-to-generation strength evaluation.

## Predeclared questions

1. Does Gumbel outperform matched PUCT on a full canonical atomic menu
   at fixed trajectories, model, belief pool and internal PUCT?
2. Does removing the fixed Gumbel Top-K=16 improve root quality when there
   are more than 16 candidate actions, or waste too much of a small budget?
3. Does deterministic neural Top-W pruning of the root improve or harm
   the two search schedulers at the same trajectory budget?
4. Is strict schema-5 inference feasible on the resulting states and actions?
   Rejection rates are a necessary condition before arena selection.

"Full" means all canonical atomic actions offered by engine enumeration
(excluding concede, folding existing canonical equivalents). It does not
mean all combinations of complete attacks, blocks, casts and mana payments.
Atomic internal menus are identical in all cells. This removes the
macro-representation confound for the cap/scheduler comparisons. An
unlimited Cartesian product of macro actions is a separate experiment.

## Native modes and menu controls

| Mode | Root menu | Root selector | Initial halving width |
| --- | --- | --- | --- |
| 1 | Full atomic | PUCT | — |
| 13 | Full atomic | Gumbel Q20 | max 16 affordable |
| 14 | Full atomic | Gumbel Q20 | largest affordable |
| 15 | Neural Top-W atomic | PUCT | — |
| 16 | Neural Top-W atomic | Gumbel Q20 | max 16 affordable |
| 17 | Neural Top-W atomic | Gumbel Q20 | largest affordable |

Modes 15–17 retain the highest neural priors (canonical tie-break), normalize
retained prior mass, and leave internal menus unpruned. For those modes,
`root_random_width` is reused as the neural Top-W cap (2–64, 0 means 64);
`internal_random_width` must be 0. Modes 13/14 require both widths zero.

The new adaptive scheduler admits the largest number of arms for which
every required elimination round can be funded. It has no fixed K limit;
it still cannot evaluate arbitrarily many arms with finite trajectories.
Gumbel noise and Q scale are identical between fixed-K and adaptive-K
variants; these modes use the Q20 preset with world_cycle=1, not the
world-aware/zero-noise preset. Modes 0–10 and collection IDs 11/12
retain their existing meanings. No training target or model format change.

## Matched-root protocol

Use the non-neural uniform-mana UCT driver and closed lists, as in P37.
For each game, first collect the committed driver trace; rerun the same
game with opt-in diagnostics on sampled post-pregame searched roots.
Two normally sampled plus two wide-biased roots/game by default; wide
selection uses the driver's raw exposed option count as a proxy.
All lanes use the same frozen schema-5 model. On every sampled root,
two matched seed streams per configuration and two separate streams
for high-budget full-atomic PUCT. Candidate/reference seed streams and
the matched admitted belief pools are checked. If the model uses public
history features, enable recording during the probe driver.

All probe rows, including unvisited actions, use canonical atomic keys.
Require exactly the intended full or Top-W menu and neural priors;
check root visits, selected action and Gumbel coverage. Probe execution
must not change the driver's committed report/trace. A rejected search
or neural inference is recorded per lane with no partial rows, substitute
Q or heuristic fallback. It must not terminate the non-neural driver.
Report attempts, rejection contexts, coverage and conditional metrics.

Default: 20 driver games, up to 80 sampled roots, two budgets (128 and
512), six modes, two separate 2048-reference streams: 26 lanes/root,
11,776 requested neural trajectories/root, at most 942,080 total plus
driver work. The native lane limit is 32. For an additional budget
screen use a fresh output directory with fewer modes or budgets.
References are noisy estimates, not ground truth.

## Run

Apply after P37b/P37c; P37d can be run independently of this experiment.
Native code changes require a new Release build:

```powershell
git apply --check p38a-gumbel-full-menu.patch
git apply p38a-gumbel-full-menu.patch
cmake -S Cards/native -B p38a-gumbel-full-menu-build
cmake --build p38a-gumbel-full-menu-build --config Release
ctest --test-dir p38a-gumbel-full-menu-build -C Release --output-on-failure
$p38Dll = (Resolve-Path "p38a-gumbel-full-menu-build/Release/cards_priority.dll").Path
```

Use the same frozen original teacher (`f606bf5c...` if still available)
for all lanes. Do not fit or change the model between lanes. Set
`$teacher` to its actual .pv path. Integration tests use a small
supported-card fixture; their outcome is not a strength estimate.

```powershell
$env:P38_NATIVE_LIBRARY = $p38Dll
$env:P38_MODEL = $teacher
python -m pytest Cards/benchmark_suite/training_data/test_gumbel_full_menu.py -q
```

Full screening:

```powershell
python Cards/benchmark_suite/training_data/benchmark_gumbel_full_menu.py `
    --library $p38Dll `
    --model $teacher `
    --output Cards/artifacts/fitting/p38a-gumbel-full-menu `
    --budgets 128 512 `
    --root-cap 16 `
    --reference-iterations 2048 `
    --worlds 4 `
    --driver-iterations 32 `
    --depth 12 `
    --settlement 8 `
    --games-per-matchup 2 `
    --roots-per-game 4 `
    --wide-roots 2 `
    --stride 8 `
    --seed 3500000000 `
    --jobs 4
```

Inspect the main report first. If there are too few binding caps or
menus wider than 16, increase root sampling or create controlled wide
fixtures; do not conclude that full and capped menus are equivalent.
To compare width 64, change `--root-cap 64` and use a new output directory;
it is informative only when the full canonical menu exceeds 64.
For an inexpensive smoke, use a fresh output with two budgets 8 and 16,
reference 32, depth 4, settlement 4, cap 2, two worlds, driver 4,
`--matchup white/red --games-per-matchup 2 --turn-limit 8`.

## Read summary.json

- `screening`: whether cap-binding and >16-arm roots actually exist,
  reference-informative and fully supported fractions.
- `attempts` and `rejection_contexts`: all lane attempts, including
  rejected cases. The diagnostic can expose unsupported actions/cards,
  not just a search bug. No fake policy or value target is produced.
- `comparisons`: independent-reference and same-configuration
  repeatability; stratified by all, ordinary, wide-selected, cap-binding,
  cap-inactive and wider-than-16 roots.
- `paired_deltas`: equal-menu Gumbel minus PUCT, adaptive minus fixed K,
  and capped minus full (matched scheduler). Common directional support
  for Q and rank; lower union TV and signed Q gap are preferred,
  higher agreement/rank are preferred, subject to reference noise.
- `work`: successful label trajectories, advances, elapsed, root/covered
  action counts, sampled worlds and strict model evaluations.

Conditional metrics require two successful candidate and both reference
streams; contrasts require additionally the matched comparator.
Root statistics are averaged before matchup-stratified game bootstrap.
Report rejection and support rates with metrics; they can create
selection bias. Wide-biased root probes do not estimate match win rate.
The paired arena is the follow-up, not part of this patch.
