# P37b — world/trajectory allocation at fixed UCT budget

## Question

P37 found that UCT 512 at four sampled worlds was a promising bootstrap teacher
budget, but two independently seeded UCT 8192/four-world references selected
the same policy group on only 65% of the 60 tested roots. Does allocating more
of a fixed trajectory budget to hidden-world coverage reduce that instability?

This is a screening experiment, not an arena or a training run. Increasing
worlds can trade off tree depth/visits per sampled position for better belief
coverage. Neither increasing worlds nor agreement with a finite-budget reference
is guaranteed to improve strength.

## Design

- Keep the P37 driver fixed: four worlds, 32 trajectories, depth 12, settlement
  eight, closed lists, the same scheduled games, same root sampling, same
  seeds and committed action hash. Probe only the precommit information set.
- Candidates: 512 **total** trajectories, requested worlds 4, 8, 16, 32, 64.
  These correspond to nominal means of 128, 64, 32, 16, 8 trajectories/world.
  Two independent candidate streams (0 and 1) per allocation. Matching the
  stream across allocations couples the random seed, but need not imply
  nested world pools or identical candidate menus.
- Two higher-budget references: 8192 trajectories, 64 requested worlds, on
  streams 2 and 3. Neither reference shares a candidate stream.
- For each candidate seed, evaluate both candidate and one reference's chosen
  action with the *other* reference's Q values. Average the four candidate /
  reference directions inside the same root. Do not treat them as independent
  observations. Minimum Q support is eight visits by default.
- Self-repeatability of each candidate and of the high-budget references;
  independent-reference action agreement, union TV (including menu changes),
  aligned TV, rank agreement on sufficiently visited common groups, signed Q
  gap. Unsupported Q comparisons remain missing; include support counts.
- Compare each allocation with the smallest world count using paired root
  differences (subtract on common supported seed/reference directions before
  aggregation). Bootstrap whole driver games stratified by matchup. For each
  paired Q/rank delta report the matched directional support fraction.
- Record requested and admitted pool slots, actual world-count histogram,
  history sampling attempts/advances/candidates/accepted worlds, frequency of
  direct fallback after attempted history sampling, rollout caps, elapsed
  time, trajectory and advance counts. Admitted pool size is not a count of
  unique hidden states. Same trajectory budget does not guarantee same wall
  time or simulator work.
- No changes to the rollout policy, mana solver, candidate limits, hidden
  world sampler or game rules. Nonterminal rollout cap still returns zero.
  Keep native world limit 64 rather than extending fixed 64-bit masks as part
  of this experiment.

Optional `--p37-control` points to the original P37 output directory. It
requires identical game/driver/stride/baseline settings and a matching
reference trajectory budget. Every replayed game must have the same committed
action hash, report, root indices, and full 512/four-world stream-0 root
statistics as P37 (excluding timestamps). We can additionally compare
repeatability of the original four-world reference pair with the new 64-world
pair on common roots. The reference pairs use different independent seeds;
this is not a same-seed world-only comparison. Their finite-sample uncertainty
still matters.

## Screening interpretation (declared before the pilot)

Primary estimates are independent-reference signed Q gap and union-TV;
secondary estimates are action/rank agreement and allocation self-repeatability.
Look for lower Q gap/TV, improvement in paired deltas, support at least 80% for
Q comparisons, no material (over five percentage point) degradation in action
or rank agreement, and actual admitted-world counts that meaningfully differ.
Inspect absolute and relative work cost (an elapsed ratio above 1.25 warrants
additional scrutiny), as well as early/mid/late coverage. If more worlds have
negligible effect or a larger gap, retain the cheaper baseline for now. If a
higher allocation looks useful, confirm the candidate(s) on fresh seeds and
a paired arena with equal total trajectory budgets before choosing the
production teacher. These are engineering screening criteria, not formal
noninferiority or significance tests; multiple allocations and a small pilot
do not establish statistical equivalence or globally optimal parameters.

## Windows commands

Apply after P37, rebuild the native library and run both regression suites:

```powershell
cmake -S Cards/native -B p37b-world-allocation-build
cmake --build p37b-world-allocation-build --config Release
ctest --test-dir p37b-world-allocation-build -C Release --output-on-failure

$p37bDll = (Resolve-Path "p37b-world-allocation-build/Release/cards_priority.dll").Path
$env:P37_NATIVE_LIBRARY = $p37bDll
$env:P37B_NATIVE_LIBRARY = $p37bDll
python -m pytest Cards/benchmark_suite/training_data/test_bootstrap_teacher.py Cards/benchmark_suite/training_data/test_uct_world_allocation.py -q
```

Smoke (one matchup):

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_allocation.py `
  --library $p37bDll --output Cards/artifacts/fitting/p37b-smoke `
  --matchup white/red --games-per-matchup 2 --driver-iterations 16 `
  --driver-worlds 4 --budget 64 --world-counts 4 8 16 `
  --reference-worlds 16 --reference-iterations 128 `
  --roots-per-game 3 --stride 4 --jobs 2
```

Main pilot (same schedule as P37):

```powershell
python Cards/benchmark_suite/training_data/benchmark_uct_world_allocation.py `
  --library $p37bDll --output Cards/artifacts/fitting/p37b-world-allocation `
  --games-per-matchup 2 --driver-iterations 32 --driver-worlds 4 `
  --budget 512 --world-counts 4 8 16 32 64 `
  --reference-worlds 64 --reference-iterations 8192 `
  --depth 12 --settlement 8 --roots-per-game 3 --stride 8 `
  --seed 3200000000 --jobs 4 `
  --p37-control Cards/artifacts/fitting/p37-bootstrap-teacher
```

If the original P37 artifacts are unavailable, omit the last argument (and
the trailing backtick on the preceding line); internal driver replay control
still runs on every game. Do not silently drop it on a baseline mismatch:
investigate the mismatch. Use a fresh output directory for a changed schedule
or DLL. The main pilot evaluates up to 60 roots x (10 x 512 + 2 x 8192) =
1,290,240 label trajectories. It can cost more than P37 because world
sampling/replay overhead is not fixed. Each completed game is saved atomically.

Outputs: `manifest.json`, `summary.json`, `games/*.json`. In summary,
`comparisons`, `paired_deltas`, `work` and `informative_contexts` are the
principal reports. No model or checkpoint is required, and this patch does
not train or export a neural network. Original P37 script and legacy native
lane layout/export are unchanged.
