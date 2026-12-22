# P37 — calibration of a non-neural bootstrap teacher

## Question and preregistered interpretation

Can a cheap, non-neural IS-MCTS driver collect representative real information
sets, while a separately budgeted UCT search supplies useful, reproducible
policy/Q labels? Which trajectory budget is sufficient to begin the next
self-play experiment?

This is a calibration, not a training run. It does not assert a global optimum
or implementation novelty. The hypotheses are:

1. At a fixed world count and seed stream, increasing trajectories will
   generally stabilize the policy and improve action ranking relative to a
   larger search.
2. The independent-seed reference is the important control. If even two
   8192-trajectory searches disagree, low-budget agreement has a noise floor.
3. At equal playing conditions, the selected low-cost budget should not
   substantially underperform the higher-budget arena reference.

Choose the smallest budget that is a plausible practical tradeoff; do not
promote solely on matched-seed agreement or win rate from a small sample.
Before collecting the full experiment, suggested *pilot screening* thresholds
are: independent action-agreement and pairwise rank-agreement within 5
percentage points of reference repeatability, independent union-TV within
0.05 of repeatability, selected-action Q support at least 80%, and mean signed
independent Q gap at most 0.05. These are engineering tolerances, not
statistical equivalence margins; show the game-clustered intervals and number
of supported roots. Confirm the selected budget on new seeds and a bigger
arena (e.g. 10 pairs per matchup). Do not infer equivalence from overlapping
confidence intervals or exclude capped games silently. If no budget meets
the screening thresholds, collect more data, increase budget, or vary the
number of worlds and investigate rollout capping before committing to a large
dataset.

## Existing teacher, unchanged

- Backend: `ismcts_uct_uniform_mana` (52), UCT selection, no network,
  no heuristic priors or learned values.
- The existing rule-valid payment-plan helper, canonical action grouping,
  bounded uniform candidate generation and hidden-world sampler remain in
  use. This is not exhaustive enumeration of all legal compounds.
- Uniform rollout uses the existing 1000-step cap; a nonterminal rollout
  returns neutral zero, **not** a material evaluator. Tree depth/settlement
  remain separate parameters. A rollout that reaches a true terminal result
  uses the engine's terminal reward. Rollout cap fraction is logged.
- Closed decklists. Same live `SearchKnowledge` and `SearchHistory` pointers
  passed to independent search calls, before any driver move is applied.
  These are not oracle-hand positions.
- All existing dispatch APIs and training code are unchanged unless the
  new opt-in probe is invoked.

## Design

For each matchup and seed, first drive a full match at a cheap fixed budget
(default 32 trajectories, four worlds). Record the real search count and
committed action hash. Deterministically thin the search indices using a
randomized offset and stride, then select roots across strata of the whole
match (default three roots per game, if enough candidates exist). Replay the
same driver and run the labels at the selected actual searched roots. Compare
every committed action and work/result counters to the first driver match.
Abort on any discrepancy. This covers the full driver game, not only initial
positions, but actual early/mid/late coverage depends on game length.

The lower-budget lanes and high matched reference share one dedicated seed
stream, distinct from the driver. A second high reference gets an independent
stream. The exact world fingerprint and canonical compound menu keys are
retained so this can be audited. All label work is separate from driver
counters. Each game is written atomically, and a manifest locks DLL/source
hashes, seeds, roster IDs and settings; reruns with the same identity resume
completed games.

The native API labels root actions without exporting model features; P37
does not yet produce trainable policy/value shards. Use the same precommit
hook in a subsequent data-collection patch to export semantic features and
teacher targets after choosing a budget.

## Metrics

- Action agreement uses the actual selected policy group, not a new argmax.
- Policy masses marginalize compound payment alternatives using summed
  visits. Q is visit-weighted within a policy group. Raw compound keys,
  visits and Qs are saved.
- Union total variation is a comparison over the union of proposed policy
  groups (including effects of menu sampling). Aligned TV is only reported
  when exact group sets match; menu Jaccard and world fingerprint agreement
  diagnose varying menus and worlds.
- Pairwise rank agreement compares sufficiently visited common groups;
  pairs tied in either estimate are omitted. Counts and support are logged.
- Signed Q gap: evaluate both the low-budget and matched high-budget selected
  actions using only the independent high-budget reference's Q estimates
  (minimum eight visits by default). No imputation for unsupported actions.
  Negative values are possible and do not imply that the lower-budget
  action is provably better. This is a sampled-search Q proxy, not true regret.
- Reference-to-reference comparison estimates repeatability of this
  particular search procedure, not Bayes-optimal or perfect-play values.
- Root metrics are averaged first within each game; bootstrap resamples whole
  games within matchup. Conditional metrics include available root and game
  counts. With only one game per matchup the stratified interval is not
  identifiable. Early (turn <=8), mid (9–16), late (17+) contexts are reported.
- Optional paired arena uses new deals, same starter and seed within each pair,
  swapping candidate and opponent controllers. Same-budget mirror requires
  exact physical action traces and result/work counters. Completed-pair
  scores leave capped games unknown; all-game score bounds include all caps.

## Suggested runs (PowerShell)

From repository root, after applying the patch:

```powershell
cmake -S Cards/native -B p37-bootstrap-teacher-build
cmake --build p37-bootstrap-teacher-build --config Release
ctest --test-dir p37-bootstrap-teacher-build -C Release --output-on-failure
$p37Dll = (Resolve-Path "p37-bootstrap-teacher-build/Release/cards_priority.dll").Path
$env:P37_NATIVE_LIBRARY = $p37Dll
python -m pytest Cards/benchmark_suite/training_data/test_bootstrap_teacher.py -q
```

Smoke (one matchup):

```powershell
python Cards/benchmark_suite/training_data/benchmark_bootstrap_teacher.py `
  --library $p37Dll --output Cards/artifacts/fitting/p37-smoke `
  --matchup white/red --games-per-matchup 2 --driver-iterations 16 `
  --budgets 32 64 --reference-iterations 128 --worlds 4 `
  --roots-per-game 3 --stride 4 --jobs 2 --phase all --arena-pairs 1
```

Full pilot calibration, ten matchups (20 games x up to 3 sampled roots):

```powershell
$p37Args = @(
  "--library", $p37Dll,
  "--output", "Cards/artifacts/fitting/p37-bootstrap-teacher",
  "--games-per-matchup", "2",
  "--driver-iterations", "32",
  "--budgets", "128", "512", "2048",
  "--reference-iterations", "8192",
  "--worlds", "4", "--depth", "12", "--settlement", "8",
  "--roots-per-game", "3", "--stride", "8",
  "--seed", "3200000000", "--jobs", "4"
)
python Cards/benchmark_suite/training_data/benchmark_bootstrap_teacher.py @p37Args --phase probe
```

This schedule performs up to 60 x (128+512+2048+8192+8192) = 1,144,320 label
trajectories, plus two cheap driver passes. Terminal rollouts can make this
much slower than bounded neural search. Start with smoke and consider the
same full command with one matchup/output directory or fewer roots first if
runtime is too high. Keep the final pilot schedule and its seed fixed when
comparing lanes.

Arena separately, after examining calibration and runtime (same arguments,
distinct automatically derived arena seeds; 2048-iteration arena reference):

```powershell
python Cards/benchmark_suite/training_data/benchmark_bootstrap_teacher.py @p37Args `
  --phase arena --arena-reference 2048 --arena-pairs 2
```

Outputs: `manifest.json`, `summary.json`, `games/*.json`. Optional arena:
`arena/manifest.json`, `arena/summary.json`, per-budget game JSON. Default
rosters use the same Python reference checkout as train_native.py
(`CARDS_PYTHON_REFERENCE`); an optional JSON roster file can override them
for integration testing. No model or checkpoint is required.
