# Bounded candidate generation and search-local reuse

The experiments use the bounded neural search. Its default combat policy
remains the ranked width-64 baseline. The experimental search and arena
accept separate combat widths for the root and internal decisions.
A width of zero keeps ranked combat. A positive width selects exhaustive
generation when the legal product fits and otherwise reserves the legal
extremes and samples unique declarations up to the cap. The sampler
draws the number of participants first when groups support a skip choice.
The random-only path stops at the cap or after bounded retries. It does
no per-creature scoring, declaration scoring, local improvement, or
score sorting. Normal canonical ordering still assigns comparable keys.
Noncombat requests continue using the ranked request and payment paths.

The cache follows exact action prefixes within each sampled world. A
cache entry stores the concrete menu, complete continuations, and
normalized priors that were already generated for that prefix. Hits
require the same rolled-forward position key. Each sample has its own
prefix roots, so a physical card slot in one sample cannot supply an
action in another. The information-set tree still shares canonical
edges and statistics across worlds. Observation updates occur on hits
at the same points as on misses. The cache's estimated menu and child
payload is capped at 8 MiB per search. It is discarded when the search
returns. Leaf values continue to be freshly evaluated.

The native regression covers the four random widths on a 512-declaration
attack fixture and a small blocking fixture. It checks legal completion,
undo, and zero scored proposals. The hidden-card fixture compares cached
and uncached work across the two hidden assignments and after a public
move, with and without the schema-4 model. The replay benchmark checks a
fingerprint of all tree moves and backed-up values for paired cached and
uncached searches in addition to the selected plan.

## What the profiling measures

Uninstrumented repeats measure process CPU and elapsed wall time. A
separate instrumented pass measures wall time inside search phases and
records their call counts. Combat ranking is inside combat construction.
Request filtering is inside the request or mana generator. Sampling
includes root admission and the generation needed to check those menus.
Neural policy and value scopes include their board encoding, action
encoding, and forward pass. These timings overlap and should be read
per scope. Menu repetitions are estimated by the same sampled-world
index, position hash, and acting information identity. Cache hits count
actual reused prefixes. Forced continuations generate menus but do not
always become information-set nodes.

Counters distinguish unique wide combat proposals, proposals actually
scored, and complete combat plans returned by generation. Request
plans count the output of the request builder. Mana plans count those
that pass validation before final filtering. The distribution tables
report menu visits and candidate totals by request type and depth.
Apply and rollback timings cover the main simulated trajectories.

## Initial position results

These are two-run CPU means at 128 trajectories. The five decisions
come from one white–red game. The final sweep ran after the separate
400-game collection completed. All three cache on/off comparisons
agreed on their trajectory fingerprints on every decision.

| Position | Ranked 64 | Ranked 64 + cache | Random 64 | Random 32 root / 16 inside + cache |
| --- | ---: | ---: | ---: | ---: |
| Turn 8 priority, 14 permanents | 148 ms | 78 ms | 148 ms | 70 ms |
| Turn 20 priority, 28 permanents | 805 ms | 438 ms | 797 ms | 445 ms |
| Turn 38 priority, 46 permanents | 1,039 ms | 1,133 ms | 1,078 ms | 1,273 ms |
| Turn 38 combat, 47 permanents | 1,922 ms | 1,570 ms | 1,859 ms | 1,430 ms |
| Turn 44 priority, 51 permanents | 1,250 ms | 1,258 ms | 1,289 ms | 1,172 ms |

On turn 20, ranked caching reduced internal menu generations from
1,369 to 827 and neural prior calls from 231 to 144. The retained
menu payload was about 283 KiB. Turn 38 priority yielded 80 hits and
turn 38 combat yielded 170. Turn 44 yielded 22. The combat cache
used about 3.5 MiB of payload. A first pass during collection measured
no gain on that combat position. The final pass measured a gain of
18%, so repeatability on large positions needs a larger sample.

On the turn 38 combat position, ranked search scored 30,080 proposals
in 14 ms of the final instrumented run. Complete combat construction
took 43 ms, including the scoring. The neural forward pass used 1.34 s
and board encoding used another 196 ms. The noncombat request planner
used 57 ms and mana planning used 1.3 ms. Random width 64 removed the
scoring and raised encoded action rows from 10,766 to 12,651 along its
different trajectories. The 32/16 cached variant encoded 8,025 actions
and used about 1.35 MiB of cache payload here.

The raw fixed-position measurements are in
`Cards/artifacts/candidate-search-build/candidate-sweep-128.jsonl`
and `candidate-sweep-128-combat.jsonl` in the same folder.

## Reproduce the position sweep

Use the archived white–red game seed `133030006`. Its action log can
be reconstructed once from the original DLL and model. The sweep reads
it to rebuild native history and knowledge without rerunning the old
agent. It uses four requested worlds, depth 16, settlement 8, and
matched model weights and search seeds. Explicit mana actions are
enabled in the comparison position for all arms.

```powershell
$build = 'Cards/artifacts/candidate-search-build'
$archive = 'Cards/artifacts/request-search-build'
$model = "$archive/archived-validation-model.pv"
$actions = "$archive/white-red-133030006-actions.jsonl"
$library = "$build/Release/cards_priority.dll"
cmake -S . -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority_test --parallel 3 -- /nodeReuse:false
ctest --test-dir $build -C Release -R '^cards_priority_test$' --output-on-failure
& "$build/Release/cards_priority_test.exe" --check-hidden-model $model

# Only needed if recreating the action log, which takes about one replay of the archived game.
$runs = 'Cards/benchmark_suite/training_data/runs'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/compare_bounded_positions.py `
    --archive "$runs/capped-transition-50t-1000-20261211/validation-128/data" `
    --archive-library Cards/artifacts/transition-build/Release/cards_priority.dll `
    --library $library --model $model --turn 44 --budget 24 --repeats 1 `
    --offer-mana --save-actions $actions --output "$build/capture-check.jsonl"

& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/benchmark_candidate_search.py `
    --actions $actions --library $library --model $model --turn 8 20 38 44 `
    --iterations 128 --repeats 2 --output "$build/candidate-sweep-128.jsonl"
```

In the final command use `--combat --turn 38` for the first searched
combat decision of turn 38. Use a fresh output filename for each run.

## Compare playing strength

Use the same model on both sides. With `--candidate-settings` the
baseline uses ranked bounded search. The candidate receives root width,
internal width, and a cache switch. The match swaps agent seats for
each seed. The deadline is per search and total measured search time
and work are reported per agent.

```powershell
& .venv/Scripts/python.exe -B Cards/tools/evaluate_native_prior.py `
    --library $library --model $model --baseline-model $model `
    --neural-value --final-neural-value --bounded-candidate --candidate-settings 0 0 1 `
    --open-lists --worlds 4 --depth 16 --iterations 4096 --clock-ms 12 `
    --pairs-per-matchup 2 --seed 161030000 --turn-limit 50 --decision-limit 1200 --jobs 2 `
    --output "$build/ranked-cache-arena"
```

Use `--candidate-settings 32 16 1 --baseline-candidate-settings 0 0 1`
to isolate the narrower random combat menus with caching on both sides.
Lazy progressive widening and cross-world menu sharing remain separate
experiments.

The initial 40-game arenas used the archived validation checkpoint and
12 ms per search. Ranked caching scored 19 wins against 17 losses with
four caps. The random 32/16 cached arm scored 20 wins against 16 losses
with four caps versus ranked without caching. Both counts were too
small to choose a default and the second comparison combined two
changes.

The larger arena uses the same fitted checkpoint on both seats
from `capped-transition-50t-1000-20261211/model/agent.pv`, trained on
900 games with 100 held out. It plays 10 seat-swapped pairs per matchup
on seed stream `162030000`, with the same 12 ms cooperative deadline.
Ranked caching finished 94 wins, 99 losses, and 7 caps. Its paired score
was 48.4% on 95 completed pairs, with a stratified bootstrap interval
of 43.2–53.2%. It completed 312,703 trajectories in 225.08 seconds of
observed search wall time, compared with 254,785 in 217.27 seconds for
ranked search without caching, a throughput increase of about 18%.

With caching enabled on both sides, random 32/16 finished 93 wins,
103 losses, and 4 caps. Its paired score was 47.4% on 97 completed
pairs, with a stratified bootstrap interval of 42.8–51.5%.
It completed 317,286 trajectories in 225.68 measured search seconds
versus 309,210 in 217.23 seconds for ranked, about 1% fewer
trajectories per measured search second. The score intervals of both
experiments span 50%. The ranked cache is the stronger throughput
candidate in this comparison. The random-width savings were local to
particular combat positions.

The full arena results, including the per-seat timing and all capped
games, are in `ranked-cache-trained-arena` and
`random32x16-trained-arena` under `Cards/artifacts/candidate-search-build`.
