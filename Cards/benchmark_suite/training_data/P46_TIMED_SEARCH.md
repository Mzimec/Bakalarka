# P46 — equal-clock search strength and efficiency

## Question

Which P45a search profile produces the strongest play given the same nominal
per-search wall-clock allowance? Equal trajectory counts are useful for
algorithmic diagnostics but do not represent equal computation. In P45a,
root-memo at 256 trajectories had 37 wins, 22 losses and one cap against
full-memo at 128; expansion at 128 was substantially faster but substantially
weaker. These were fixed-iteration results, not equal-clock results.

## Prespecified design

- Compare root-memo, depth2-memo and expansion against full-memo at **10, 25,
  50 and 100 ms**. Optionally add expansion-root-view explicitly.
- Same frozen H32/schema-5 teacher, precision 2, projection reuse 1, cached
  mode-4 compound menus, no heuristic fallbacks and no exploration noise.
- Four requested worlds, depth 12, settlement 8, identical limits (50 turns,
  8000 decisions); pregame searches are timed too.
- Each clock/profile cell plays the ten colour matchups, one paired deal each
  in the default screening (20 games). Both games in a pair keep the physical
  decks, deal and starting player fixed; agents exchange seats. The same
  arena seed schedule is shared across cells to aid exploratory comparisons.
  Run more pairs and a fresh seed for confirmation, not on this screening seed.
- Exact fixed-iteration mirror pair per profile (including full-memo) checks
  deterministic plumbing. Timed homogeneous full-memo control pair per clock
  is descriptive; time-dependent trajectory counts are not deterministic.
- Primary metric: paired match score and separate cap-aware score bounds with
  whole-pair bootstrap intervals. One pair per matchup is only screening;
  bootstrap variation within a matchup cannot be estimated from one deal.
  Do not promote a production teacher from this matrix.
- Secondary metrics: actual per-search latency, p50/p95/p99/max latency, clock
  utilization, overshoot, safety-ceiling hits, cache-limited searches, actual
  trajectories, physical neural forwards, visited information-set tree nodes,
  macro transitions/branching depth, and requested/admitted/visited world slots.

## Native clock and safeguards

New API `cards_play_timed_neutral_candidate_match` reuses strict mode 4 and
P45a counters. A shared `budget_ns > 0` is a cooperative deadline beginning
before enumeration of the live legal menu. It includes sampled-world admission,
root preparation, tree traversal, inference, final selection and plan generation.
The observed elapsed time ends before the Python decision callback and the
committed action; forced moves or reused continuations receive no independent
search clock. Budget 0 is reserved for fixed-iteration controls.

A trajectory cannot be interrupted midway through a backup. Complete the first
round over admitted worlds, then check time between trajectories; subsequent
rounds can be partial. World admission can itself consume the clock.
The final selection and rollback can overrun. Report every excess, and the
fraction exceeding the clock by more than 20%. Do not claim a hard deadline.

The default trajectory ceiling is 32768, configurable through 65536.
A cheap root reaching that ceiling can use less than its requested budget.
The timed expansion lane also stops after backing up its last trajectory if
its 8 MiB cached-menu payload limit is reached (there will be no next trajectory
on that unretained menu). This is separately counted. If a valid backup or the
first round cannot complete, reject the game; do not score a failed search as a
loss. Fixed-iteration expansion retains P45's rejection behavior.

The report flags ceiling or menu-cache saturation above 1%, >20% clock overruns
on more than 5% of roots, or mean search times outside a 0.8–1.2 ratio. These
are prespecified descriptive quality flags, not confidence tests or proof
of equal compute. Even strict equal nominal deadlines are not necessarily
equal total game cost (search counts differ). Use one worker for final timing
confirmation; parallel scheduling changes wall-clock opportunities.

Full-memo is the existing settled-frontier search, not an unconditional
depth-12 rollout: it can stop after expansion of an unvisited edge once the
world is settled, or at the existing depth/settlement cutoff. Expansion stops
before a newly scored concrete retained menu and uses the joint policy/value
result. A physical-menu expansion is not the same as a globally novel
information-set node. Macro transitions include forced actions; several atomic
actions in a compound continuation count as one transition. Branching depth is
the number of backed-up tree edges; both metrics cover complete trajectories.

## Run (Windows PowerShell, from repository root)

Apply this patch **after P45 and P45a**. The C++ ABI is additive, but requires a
new native build:

```powershell
cmake -S Cards/native -B p46-timed-search-build -DCARDS_INFERENCE_AVX2=ON
cmake --build p46-timed-search-build --config Release
ctest --test-dir p46-timed-search-build -C Release --output-on-failure
$p46Dll = (Resolve-Path "p46-timed-search-build/Release/cards_priority.dll").Path
$env:P46_NATIVE_LIBRARY = $p46Dll
$env:P45_NATIVE_LIBRARY = $p46Dll
python -m pytest Cards/benchmark_suite/training_data/test_timed_search.py Cards/benchmark_suite/training_data/test_search_efficiency.py -q
```

```powershell
python Cards/benchmark_suite/training_data/benchmark_timed_search.py `
  --library $p46Dll `
  --model $teacher `
  --output Cards/artifacts/fitting/p46-timed-search `
  --clock-ms 10 25 50 100 `
  --profiles root-memo depth2-memo expansion `
  --worlds 4 `
  --max-iterations 32768 `
  --depth 12 `
  --settlement 8 `
  --pairs-per-matchup 1 `
  --turn-limit 50 `
  --jobs 4 `
  --precision 2 `
  --reuse 1 `
  --seed 4290000000 `
  --timeout-seconds 7200
```

This schedules 240 actual arena games, eight fixed controls and eight timed
control games. Use `--clock-ms 10 50` for a 120-game initial screen.
Use `--rosters path/to/rosters.json` if the reference Python checkout is
unavailable (same roster name/count mapping as P37). For confirmation use a
fresh output folder, `--seed 4292000000`, `--pairs-per-matchup 5` or more, and
`--jobs 1`. Seed ranges include the mirror offset and must fit uint32.

Send `Cards/artifacts/fitting/p46-timed-search/summary.json` after completion.
Each completed game is written atomically to the corresponding cell directory;
the summary preserves completed cells and progress on rejection, timeout or
interrupt. No automatic resume into an existing output directory. Reports
include the actual sample triples (latency ns, trajectories, nodes) in each
game file for reproducible quantiles.
