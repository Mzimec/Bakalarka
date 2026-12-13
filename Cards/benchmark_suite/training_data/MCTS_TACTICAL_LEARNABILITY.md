# Learning from native tactical positions

This diagnostic tests whether the normalized policy and value model can
learn strategically meaningful choices in a small set of game positions.
The positions come from the engine's scripted tactical scenarios. The
benchmark is supervised and intentionally reuses the training positions.

## Fixture and label construction

The native tactical executable exports each verified position, its existing
search evidence and the scripted action. The benchmark reopens the position
with the same DLL, obtains the legal atomic menu and uses the engine's normal
information-set feature encoder. The binary fixture archive is an internal
replay artifact. Network inputs use the acting player's visible features.

Each root gets five independent material UCT searches at 1,024 trajectories
and eight worlds. When the scripted result and search consensus disagree,
the benchmark repeats the five searches at 4,096 trajectories. A root
requires at least four agreeing seeds and agreement with the scripted
action or a supported near-tie. A near-tie requires both moves to receive
at least eight visits in every seed and their Q difference to be within
.025 in every seed. The policy label is uniform over this acceptable set.
Root visits, Q values and votes are also archived.

The scripted move and the most visited alternative are applied to fresh
copies of the position. The successor is searched with five different
seeds at 512 trajectories. Its label comes from that independent material
search, with the sign adjusted to match the encoded actor. The successor
samples may have empty action menus. A successor needs a reference spread
of at most .25 to enter training. Terminal successors have exact labels
archived for inspection and are skipped as training inputs because the
live search handles them directly.

The first archive exported 38 roots and admitted 37 by the label gate.
The full mana-payment menu for `mana/pay-green-around-lethal-shock` was
rejected by the tactical encoder. The remaining training split contains
28 roots and 54 independently labeled successors. The held-out split has
eight roots. `bluff/hold-glint-hidden-land` has the same encoded menu as its
hidden-shock training counterpart. That pair checks the visibility boundary.
The benchmark also reports the seven held-out roots with distinct encoded
states, with any duplicate successor observations omitted from that slice.

## Fit and measure

Both normalized schemas use width 32, the same references, MSE value loss,
no auxiliary transition loss and no weight decay. Each matched optimizer
step uses eight root positions. Value-only and joint training add eight
successors using a separate deterministic RNG. This gives policy-only and
joint training the same policy exposure and value-only and joint training
the same value exposure. Exported checkpoints preserve optimizer state and
the pooling configuration.

The report records policy KL, acceptable-action probability, top-1 and top-3
accuracy, value MSE by sample type, rank agreement on successor pairs with
a reference gap of at least .05, and state saturation. Raw state and action
conflicts are reported separately from the distances between learned
embeddings. Conversion of approximate signed value labels to expected
score yields a soft-target Brier score. It measures agreement with the
reference targets for this experiment.

The initial and final models are evaluated with the native atomic policy,
bounded neural prior with material leaves, UCT with learned leaves, and full
bounded PUCT. The fixture benchmark includes bounded heuristic PUCT with
material leaves and the modular agent as baselines. It uses 24, 128 and
256 trajectories, four worlds, depth 12, and three fixed search seeds.
It records wall time, completed trajectories, and actual chosen actions.
The full-MCTS runs at this stage use fixed work budgets.

## Commands

Run from the repository root in PowerShell.

```powershell
$python = ".venv/Scripts/python.exe"
$suite = "Cards/benchmark_suite/training_data"
$build = "Cards/artifacts/stabilization-groups-build"
$library = "$build/Release/cards_priority.dll"
$tactical = "$build/Release/cards_tactical_benchmark.exe"
$data = "$build/real-tactics"

cmake -S . -B $build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_tactical_benchmark --parallel 2 -- /nodeReuse:false

& $python -B "$suite/tactical_training_data.py" --library $library --tactical $tactical --output $data
$common = @("--library", $library, "--data", $data, "--updates", 1000)
foreach ($seed in 71, 72, 73) {
    foreach ($objective in "policy", "value", "joint") {
        & $python -B "$suite/fit_tactical_positions.py" @common --schema 5 --seed $seed --objective $objective --output "$data/matched-schema5-$objective-$seed"
    }
    & $python -B "$suite/fit_tactical_positions.py" @common --schema 4 --seed $seed --objective joint --output "$data/matched-schema4-joint-$seed"
}
& $python -B "$suite/fit_tactical_positions.py" --library $library --data $data --schema 5 --seed 71 --objective joint --updates 5000 --output "$data/intensive-schema5-joint-71"
```

The reference collector resumes using its completed rows when the DLL,
fixture archive and search settings match. Each fit writes to a new
directory. `summary.json` contains per-position actions, loss curves,
collision diagnostics and bounded search results. The held-out positions
are fixed before collection and do not determine the selected checkpoint.

## Results on the first archive

Schema 5 learned 27 of the 28 training decisions in all three policy-only
fits and all three joint fits after 1,000 updates. Joint value MSE was
.0244–.0370 across seeds, compared with about .41 for the seed 71 initial
model. Value-only MSE was .0257–.0348. This sample gives no evidence that
the two heads prevent each other from learning the supervised targets.
The value labels are finite-depth material estimates on this dataset.

With 5,000 updates and seed 71, joint Schema 5 reached MSE .0110, policy
KL .0257 and 20/22 correctly ordered successor pairs. It still chose
27/28 expected direct actions. The fit took about 308 process CPU seconds.
The normalized Schema 4 fits also reached 27/28 in each seed. Their mean
joint value MSE was .0293, compared with .0289 for Schema 5.

These are paired fixture trials across the three initialization seeds
using 24 trajectories and three fixed search seeds per fixture. Each
initialization sees the same held-out fixture set, so the trial count
does not represent independent tactical scenarios.

| Schema 5 metric | Initial | Joint after 1,000 updates | Heuristic PUCT with material |
| --- | ---: | ---: | ---: |
| Training positions, direct policy | 37/84 | 81/84 | — |
| Training positions, full bounded PUCT | 188/252 | 234/252 | 198/252 |
| Distinct held-out positions, direct policy | 4/21 | 12/21 | — |
| Distinct held-out positions, full bounded PUCT | 39/63 | 36/63 | 54/63 |
| Distinct held-out positions, UCT with learned value | 43/63 | 54/63 | — |

The 5,000-update checkpoint scored 84/84 with full PUCT on the training
fixtures and 12/21 on the distinct holdouts. The initial result was
59/84 and 15/21, respectively. Stronger fitting improved the supervised
decisions and did not improve held-out full search in these experiments.

### Counterspell target collision

All six joint models miss `stack/counter-lethal-instead-of-bait` when
choosing directly after 1,000 updates. The intensive checkpoint still
misses it. Both choices target different `Shock` spells on the stack.
The action arguments reference different entity slots, but their feature
and semantic rows are identical for the action scorer. The scorer sees
the same input for countering the bait and countering the lethal spell.
The exact canonical projection audit found this single incompatible
action pair and no conflicting exact state targets in the archive.

The tied logits put at most half the probability on the scripted choice
in that position. That sets the minimum mean policy KL to at least
`log(2) / 28 = .02476` on these roots. The 5,000-update result is close
to that floor. The scorer needs access to what each targeted spell is
about to affect. More optimization or hidden dimensions alone cannot
recover information absent from that projection.

### Normalized Schema 4 versus Schema 5 in games

We also fitted Schema 4 with both means on the original paired 60-game
archive, using the same teacher labels, seeds and optimizer settings as
the Schema 5 models. The following games use matching arena seeds and
24 trajectories.

| Initialization seed | Schema 5 vs. 4, both with sums | Schema 5 vs. 4, both with means |
| --- | ---: | ---: |
| 71 | 29–11 | 21–19 |
| 72 | 30–10 | 23–17 |
| 73 | 34–6 | 17–23 |
| Total | 93–27 | 61–59 |

The seed 71 dual-mean 50 ms arena ended 8–8. The earlier Schema 5 win
margin largely disappears with both inputs normalized in this pilot,
while the tactical learning results also remain close. These samples
do not establish a strategic advantage for requirement factorization
after controlling pooling. The separate reduction in relation rows
remains an inference-work advantage.

### BCE pilot on the tactical targets

Seed 71 value-only BCE achieved training MSE .0303 and 18/22 ranked
successor pairs after 1,000 updates. MSE training achieved .0271 and
17/22. On the distinct holdout, MSE training had lower value error
(.1211 versus .1859), and both scored 2/3 on the ordered pairs. This
small comparison gives no reason to switch the default objective.
