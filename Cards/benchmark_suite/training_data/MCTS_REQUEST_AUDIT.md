# Native MCTS request architecture audit

The engine has separate rule legality, AI candidate generation, and
search selection. The full rules menu continues to exist for a human
or an exact rules query.

| Area | Native behavior and implementation decision |
| --- | --- |
| Composite actions | Ranked UCT already builds complete same-actor requests for staged targeting, multi-discard and sacrifice, damage allocation, and trigger ordering. It checks each step on a reversible position. Complete mana plans evaluate different sources before executing the cast. The live match loop can commit a chosen plan with ordinary rules requests. |
| Mana equivalence | The normal payer handles single and implicit payments. The ranked alternative generator bounds the search and folds ordinary basic lands by color. It retains source identity for affected or distinct lands, including on layered or attached boards. Full equivalence for arbitrary future rules is still open. |
| Combat | Ranked UCT already constructs declarations from per-creature options. It keeps small products exhaustive, caps wide menus at 64 declarations by default, and mixes extremes, sampled plans, and scored plans. Wide ranked menus now draw the number of participating creatures first to spread the random proposals across group sizes. |
| Other wide requests | Ranked requests cap composed proposals and some damage menus during generation. Some atomic menus, including target pairs, still arrive from the rules via complete enumeration. General lazy generation across all request types needs a separate rules-interface change. |
| Candidate stability | Candidate selection uses canonical visible action keys and a reproducible seed during one search. The existing ranked generators can regenerate the slate on a visit. Retaining the candidate list per node would require a representation that can be resolved across sampled worlds with different physical slot assignments. |
| Belief | Each normal search creates temporary worlds using the visible knowledge and bounded replay history. The live match updates public knowledge after every committed move, including steps from a plan. The experiments for persistent sampling and retained UCT statistics use separate backends. A learned belief update and evidence policy for meaningful passes are still separate work. |
| Persistence | A complete plan shares the worlds and trajectory budget of one search. There is no live rerooting or trajectory extension for the plan after the search returns. Extending that scope requires identifying each composite request, replaying the committed prefix in every admitted world, and invalidating retained statistics when evidence changes. |
| Large-state costs | The 50-turn cap alone did not prevent the earlier 1,039-second validation game. The existing relation-forward reproduction measures inference as relation counts grow. Combat generation, action encoding, inference, and simulator work need separate measurements to identify what the new path saves. |

The opt-in `puct-final-bounded` teacher uses the ranked UCT candidate
generators with neural PUCT and a neural final leaf value. If a cast has
several proposed payments, the variants share the cast's prior mass.
The live match applies the selected continuation in order and abandons
it if the next step becomes illegal, belongs to a different actor, or
a prefix reveals new hand or library information or changes the chance
cursor.
Training reports marginal visits on each represented first strategic
action, combining all its complete variants. Its atomic action encoder
therefore keeps its current vocabulary. Staged subchoices committed by
the plan do not get a new search or an independent policy target.

The request-tier budget is selected once at the root of that plan. A
quarter of eligible decisions draw the full budget. Cheap decisions
retain value and combat transition supervision and use no root
exploration. A frame's arena and validation settings should remain fixed
when comparing trained agents. The pilot budgets and exact collection
commands are in [Native training commands](TRAINING_COMMANDS.md).

The next persistence experiment should compare the current complete
plans to scoped continuation with equal search compute. Retain the
admitted worlds only within an explicitly identified composite request,
test invalidation on a reveal or changed actor, and separately measure
world reuse with fresh statistics and reuse of validated subtree
statistics. Independent-action persistence and Gumbel stay experimental.

## Focused verification

The native regression suite exercised the bounded teacher's complete mana
and combat plans, including play and rollback. The 10-game smoke run
completed collection, a weighted training epoch, and native export.
Every retained training row matched its recorded trajectory budget,
policy weight, and total root visits. A separate one-shard run verified
that the generation command forwards budget and timing settings.

The two smoke runs used six training and four validation seeds, four
sampled worlds, depth 8, and a 20-turn cap. Both used the request-specific
budgets for training and 256 trajectories for validation.

| Worker CPU time | Ordinary neural teacher | Bounded neural teacher |
| --- | ---: | ---: |
| Six training games | 43.19 s | 23.08 s |
| Four validation games | 249.55 s | 138.89 s |

The bounded teacher can choose different moves from the same starting
seed. The sample demonstrates the training and timing pipeline on a short
cap and provides a preliminary runtime observation.

## Verification on the archived white–red game

`compare_bounded_positions.py` drives the archived ordinary neural game
with its pinned DLL and model. It applies the committed moves to a
second position owned by the current DLL. This reconstructs the native
history and knowledge used by both measured searches. The harness
rejects an illegal replay move, a changed turn, phase, or actor, and a
search that mutates the root or misses its trajectory budget.

At the first searched priority or combat decision of each requested
turn, it alternates ordinary root search and bounded complete-plan
search. Both request four worlds using the same decision seed and
history, depth 16, settlement allowance 8, and model. The same seed
controls sampling. The comparison records the admitted world count
and replay work. `--offer-mana` enables
explicit mana choices for both arms on the comparison position. The
archived game itself continues with its original menu flags.

From the repository root in PowerShell, after building the release DLL
and test executable:

```powershell
$runs = 'Cards/benchmark_suite/training_data/runs'
$build = 'Cards/artifacts/request-search-build'
$archive = "$runs/capped-transition-50t-1000-20261211/validation-128/data"
$model = "$runs/alphazero-scale-a-20261211/initial.pv"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& "$build/Release/cards_priority_test.exe" --check-hidden-model "$model"
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/compare_bounded_positions.py `
    --archive "$archive" --archive-library Cards/artifacts/transition-build/Release/cards_priority.dll `
    --library "$build/Release/cards_priority.dll" --model "$model" --seed 133030006 `
    --turn 8 20 38 44 --budget 24 64 128 256 --repeats 2 --offer-mana --profile-root `
    --output "$build/bounded-133030006-profile.jsonl"
```

The JSONL records process CPU, wall time, candidates at the root,
simulator advances, sampling work, and counts of neural priors and
values. Optional root diagnostics report feature and forward timings,
graph row counts, and cold allocation of relation buffers for a policy
call over the visible atomic menu. They are outside the search timings
and do not measure feature or action generation across all visited nodes.

The fixed-position run completed all four budgets with two repetitions
on each of four positions. The table shows mean worker CPU at 128
trajectories and deterministic search work per repetition.

| Turn | Permanents | Ordinary CPU | Bounded CPU | Neural prior calls, ordinary → bounded | Advances, ordinary → bounded |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 14 | 0.156 s | 0.141 s | 186 → 146 | 1,366 → 1,301 |
| 20 | 28 | 0.586 s | 1.094 s | 261 → 231 | 1,449 → 1,646 |
| 38 | 46 | 3.109 s | 1.086 s | 1,164 → 258 | 2,841 → 1,683 |
| 44 | 51 | 3.336 s | 1.188 s | 1,087 → 264 | 2,452 → 684 |

Both late positions were faster at every tested budget, including
2.56× and 2.53× at 256 trajectories. Turn 20 was slower at every
tested budget. The late gains occur on identical starting decisions
with less downstream simulator and neural work. A lower call count
alone does not explain the cost per call. The archived training rows
from this game also show median relation counts of 434 through turn 11,
1,528 on turns 20–30, and 2,773 on turns 38–45. Those rows select
different decisions within the same game. Full-search category timing
is still needed to apportion the cost of menu generation, encoding,
and inference.

The raw fixed-position measurements are in
`Cards/artifacts/request-search-build/bounded-133030006.jsonl`. The
optional encoder diagnostic was smoke-tested separately on turn 1.
The benchmark used a portable model re-exported from the archived
`initial.npz` because the workspace process could not read the
original `initial.pv`. The regenerated model matched the archived
SHA-256 exactly.

The CTest regression checks that two hidden assignments produce the same
bounded plan and search work at the initial position and after a public
move, when the observer's information is identical. The schema-4 model
check also compares the visible menu, feature rows, logits, and value at
both positions. Once priority passes to the opponent, only the opponent
holding Counterspell can cast it. The fixture covers two explicit
positions and traverses later nodes in both searches.

## Paired collection with the archived seed cohort

The archived validation seed is the configured base seed plus
`1_000_000 + 2_000_000 * matchup_index + game_index`. To preserve the
same seeds and starting seats in all four arms, use the training split
with its base seed increased from `128030000` to `129030000`. Leave
the exploration parameters at zero so the experiment measures budget
randomization without adding root noise or visit sampling.

```powershell
$output = "$runs/bounded-architecture-100"
$arms = @(
    @{Name='ordinary-fixed'; Teacher='puct-final-neural'; Extra=@()},
    @{Name='bounded-fixed'; Teacher='puct-final-bounded'; Extra=@()},
    @{Name='ordinary-tiered'; Teacher='puct-final-neural'; Extra=@('--tiered-budgets')},
    @{Name='bounded-tiered'; Teacher='puct-final-bounded'; Extra=@('--tiered-budgets')}
)
foreach ($arm in $arms) {
    $out = Join-Path $output $arm.Name
    New-Item -ItemType Directory -Force $out | Out-Null
    $extra = $arm.Extra
    & .venv/Scripts/python.exe -B Cards/tools/train_native.py collect `
        --library "$build/Release/cards_priority.dll" --output "$out/data" `
        --teacher $arm.Teacher --teacher-model "$model" --schema 4 --opponent-features --open-lists `
        --seed 129030000 --games-per-matchup 10 --validation-games 0 --shard-size 1 --jobs 6 `
        --iterations 256 --worlds 4 --depth 16 --turn-limit 50 --decision-limit 1200 `
        --cutoff-value -0.05 --transition-worlds 4 --game-timings @extra `
        2>&1 | Tee-Object -FilePath "$out/collection.log" -Append
    if ($LASTEXITCODE -ne 0) { throw "Collection failed for $($arm.Name)." }
}
```

For a pilot that preserves the eventual 100-game schedule, add
`--max-shards 2` and resume with the same settings. The fixed arms use
256 trajectories in every searched request. Tiered arms draw the
request-dependent caps from the training budget policy. These runs
compare collection cost and game outcomes across the same seed cohort.
Agent strength still requires direct matches at matched compute.

```powershell
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/summarize_bounded_games.py `
    --run $output --output "$output/summary.json"
```

The summary can also read a partial run. Each comparison uses its
intersection of completed seeds. Candidate counts come from retained
examples. The native collector's observed-root counts cover more
decisions than the retained examples. The summary includes timing
percentiles, truncated games, position and policy target throughput,
and the number of retained examples from turn 30 onward.

The two-game-per-arm pilot covered white–blue and white–black with
matching seeds in all arms. Both tiered arms retained policy targets
for 11 positions each. The ordinary and bounded fixed arms retained
50 and 47 policy targets. The pilot checks the benchmark wiring and
training masks. It does not estimate long-game tail performance.

### Completed 100-seed collection

All four arms completed the same 100 seeds. Times are worker CPU
seconds per game. Every game remains in the timing summary, including
games that reached a cap.

| Arm | Mean | Median | p90 | p99 | Max | Positions | Policy targets | Positions at turn 30+ | Capped games |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary fixed | 128.66 | 42.62 | 218.87 | 1,354.70 | 2,033.11 | 2,415 | 2,415 | 144 | 3 |
| Bounded fixed | 84.72 | 28.77 | 122.48 | 967.07 | 1,598.69 | 2,426 | 2,426 | 159 | 4 |
| Ordinary tiered | 33.65 | 11.11 | 55.70 | 482.40 | 588.48 | 2,417 | 611 | 168 | 3 |
| Bounded tiered | 12.39 | 6.84 | 24.87 | 96.43 | 170.33 | 2,359 | 592 | 92 | 0 |

Bounded fixed reduced total CPU by 34% versus ordinary fixed and was
faster on 76 seeds. Bounded tiered reduced total CPU by 63% versus
ordinary tiered and was faster on 82 seeds. Bounded tiered produced a retained
policy target per 2.09 CPU seconds versus 3.49 for bounded fixed. It
retained fewer examples at turn 30 or later. These are counts from the
same reservoir settings, so they describe the training data actually
saved.

Gameplay divergence matters. White–red seed `133030006` took 71.73 s
in ordinary fixed and 564.44 s in bounded fixed. They reached turns 15
and 35 respectively. The same seed took 588.48 s in ordinary tiered
and 19.14 s in bounded tiered, ending on turns 43 and 21. White–blue
seed `129030008` finished naturally on turn 47 in ordinary fixed after
2,033.11 s, and on turn 49 in bounded tiered after 170.33 s. The paired
position experiments are needed to measure cost on the same board.

The per-seed result is in `runs/bounded-architecture-100/summary.json`.
This collection predates the opt-in random combat and menu cache
experiments. Neither feature contributed to its timing improvements.
Their follow-up is documented in [Bounded candidate generation and search-local reuse](MCTS_CANDIDATE_EXPERIMENT.md).

## Separate playing-strength arena

Use the same model on both sides to isolate the architectural change.
The arena plays each seed twice, swapping which agent controls each
deck. A cooperative deadline applies to each search, with a large
iteration ceiling. The total measured search wall time and trajectory
count per side are recorded because queued plans can change the number
of searches a side starts.

```powershell
& .venv/Scripts/python.exe -B Cards/tools/evaluate_native_prior.py `
    --library "$build/Release/cards_priority.dll" --output "$output/arena-25ms" `
    --model "$model" --baseline-model "$model" --neural-value --final-neural-value --bounded-candidate `
    --open-lists --worlds 4 --depth 16 --iterations 4096 --clock-ms 25 `
    --pairs-per-matchup 10 --seed 161030000 --turn-limit 50 --decision-limit 1200 --jobs 1
```

The eight-game smoke test with a 2 ms deadline exercised both neural
heads on both sides. All games reached its six-turn ceiling, so it
provides no win-rate estimate.
