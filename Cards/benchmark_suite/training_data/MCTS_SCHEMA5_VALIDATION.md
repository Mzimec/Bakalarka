# Schema 5 reproducibility and head ablations

The original [Schema 5A pilot](MCTS_SCHEMA5_REQUIREMENTS.md) used
60 training games and 20 red validation games per schema. The red
arena used fresh seeds. This study reuses the recorded teacher games
and checks sensitivity to initialization and exported epoch before
changing the representation.

## Reproduce the initialization comparison

From the repository root in PowerShell:

```powershell
$python = '.venv/Scripts/python.exe'
$original = 'Cards/artifacts/schema5-build'
$build = 'Cards/artifacts/schema5-validation-build'
$library = "$build/Release/cards_priority.dll"
cmake -S . -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority_test --parallel 3 -- /nodeReuse:false
& $python -B Cards/benchmark_suite/training_data/replicate_schema_comparison.py `
    --source "$original/red-holdout" --library $library `
    --output "$build/five-seed-replication" --seeds 71 72 73 74 75 `
    --budgets 24 50ms --fit-jobs 3 --arena-jobs 4
```

Each seed fits both models for two epochs with width 32. The normal
export uses validation loss, and `epochs/epoch-001.pv` and
`epochs/epoch-002.pv` retain the corresponding portable models for
controlled comparisons. Evaluations use the same arena seeds across
initializations. The report gives each seed's paired score plus a
bootstrap over initialization seeds, conditional on the fixed
dataset, deck pool and arena seeds.

| Initialization | 24 trajectories W–L–cap | Paired score | 50 ms W–L–cap | Paired score |
| --- | ---: | ---: | ---: | ---: |
| 71 | 33–7–0 | 82.5% | 38–2–0 | 95.0% |
| 72 | 30–10–0 | 75.0% | 21–19–0 | 52.5% |
| 73 | 31–9–0 | 77.5% | 30–10–0 | 75.0% |
| 74 | 0–0–40 | unavailable | 0–0–40 | unavailable |
| 75 | 39–0–1 | 100.0% | 34–0–6 | 100.0% |

Across the four scorable initializations, mean paired scores were
**83.75% at 24 trajectories** and **80.63% at 50 ms**. The seed
bootstrap intervals were 76.25–94.38% and 63.13–97.50%,
respectively, conditional on the fixed data and match seeds.
Treating capped games as draws as a separate sensitivity check
gives 76.75% and 73.00% across all five initializations. Every
seed 74 game hit the turn cap at both budgets. Seed 75 retained
19 complete pairs at 24 trajectories and 14 at 50 ms. The raw
per-seed results are in
`Cards/artifacts/schema5-build/five-seed-replication/summary.json`.

## Isolate the learned heads

The bounded ablations share the full model's ranked candidate
generator, payment plans, sampled-world settings and menu cache.
`--head-ablation prior` uses neural PUCT with the material evaluator.
`--head-ablation value` uses UCT without neural priors and evaluates
leaves with the model. `--policy-only` scores the atomic menu directly,
so its action representation and opening decisions differ from
bounded search.

```powershell
$source = "$original/red-holdout"
$models = @('--model', "$source/schema-5/agent.pv", '--baseline-model', "$source/schema-4/agent.pv")
$arena = @('--library', $library, '--open-lists', '--holdout-deck', 'red',
    '--worlds', '4', '--depth', '12', '--iterations', '24', '--seed', '302030000',
    '--pairs-per-matchup', '5', '--turn-limit', '50', '--decision-limit', '1200', '--jobs', '3')
$bounded = @('--neural-value', '--final-neural-value', '--bounded-candidate',
    '--candidate-settings', '0', '0', '1', '--baseline-candidate-settings', '0', '0', '1')
& $python -B Cards/tools/evaluate_native_prior.py @models @arena @bounded `
    --head-ablation prior --output "$build/reproduce-prior"
```

Change `prior` to `value` for the value-only arm. Replace `@bounded`
and the head flag with `--policy-only` for the atomic arm. Point both
model flags at the same epoch for a checkpoint-selection ablation.

| Seed 71 arm | Schema 5 wins | Schema 4 wins | Caps | Paired score |
| --- | ---: | ---: | ---: | ---: |
| Atomic policy, selected checkpoints | 35 | 5 | 0 | 87.5% |
| Bounded neural prior + material | 22 | 18 | 0 | 55.0% |
| Bounded UCT + learned value | 10 | 30 | 0 | 25.0% |
| Full PUCT, selected checkpoints | 33 | 7 | 0 | 82.5% |
| Full PUCT, both epoch one | 11 | 29 | 0 | 27.5% |
| Full PUCT, both epoch two | 0 | 38 | 2 | 0.0% |

Checkpoint choice and the interaction between the two heads matter
for this seed. The two capped games left 18 complete seed pairs in
the epoch-two comparison. The atomic-policy result applies to that
decision backend. It cannot establish the contribution of the
prior inside the bounded PUCT search.

## Use a separate generalization test

With `--generalization-deck red`, both the optimizer and
checkpoint-validation games exclude every red matchup. Validation
uses separate seeds from the six retained matchups. The four red
matchups are reserved in the dataset manifest. The same setup can
reserve decks containing a named card using
`--generalization-card` in the collector or iterative learner.
Promotion arenas use the retained matchup pool.

`run_schema_comparison.py --generalization-deck red` evaluates the
two exported students on red only after fitting. A teacher imported
from the original all-deck run still has red experience. A strict
teacher-chain holdout requires starting the chain within the
restricted pool. A 12-game collection check verified six training
and six validation games with red absent from both.

The larger comparison uses a fresh dataset seed and reserves red
for testing. Each schema collects 600 training and 48 validation
games before fitting. The first paired fit uses seed 71, with
seeds 72 and 73 reusing those same datasets afterward. Evaluation
uses ten seat-swapped pairs per red matchup at 24 trajectories
and 50 ms. Collection and fit work stay separate from the arena
cost. Progress is written to
`Cards/artifacts/schema5-validation-build/scale-600.log`.

## Inspect model saturation and value rankings

`profile_schema_latents.py` measures relation norms, state
pre-activations, saturation, effective rank, entropy and prediction
accuracy on the saved data. `rank_schema_leaves.py` compares
model values after individual legal actions against the Q order of a
larger bounded search.

```powershell
& $python -B Cards/benchmark_suite/training_data/profile_schema_latents.py `
    --source "$original/red-holdout" --library $library --output "$build/latents.json"
```

On the 535 red validation positions, Schema 5 reduced the mean
relation-pool L2 norm from 767.4 to 480.2. At `abs(tanh) >= .99`,
both checkpoints were heavily saturated. The measured fractions
were 99.72% for Schema 4 and 99.14% for Schema 5. Their centered
effective ranks were 1.00 and 1.25, respectively. The value
Brier scores were .252 and .301. These observations motivate
testing pooling scale separately from graph factorization.

The archived validation sample covered 176 early and 359 middle-game
positions. At four additional white–red replay roots, a 512-trajectory
reference ranked actions with at least four visits. The two student
values were evaluated just after applying each atomic action, from
the root actor's perspective and with the public history prefix held
fixed. Schema 5 agreed with 57.1% versus Schema 4's 23.8% of ordered
pairs at turn 8. At turn 20 the scores were 60.0% and 66.7%.
Both values were constant across the tested actions at turns 38 and
44, while the reference Q values still distinguished some pairs.
This diagnostic compares one concrete successor with a search Q
aggregated over sampled worlds and possible continuations.

The existing tactical suite also ran the two selected checkpoints on
38 scripted positions with eight search seeds each. At 24 trajectories
the legacy IS-MCTS neural evaluation selected the expected move on
240/304 calls for Schema 4 and 202/304 for Schema 5. The corresponding
material-leaf runs scored 248/304 and 234/304. These trials share
positions across seeds and use the tactical suite's ordinary IS-MCTS
menus. The matched bounded arenas measure a different task.

```powershell
cmake --build $build --config Release --target cards_tactical_benchmark --parallel 2 -- /nodeReuse:false
& "$build/Release/cards_tactical_benchmark.exe" --leaf-value-study "$source/schema-5/agent.pv" `
    --iterations 24 --worlds 4 --depth 12 --reference-iterations 128
```
