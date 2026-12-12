# Trénink Deep Sets s veřejnou historií a cíli učitele

## Co sbíráme

Každý příklad má stav a menu z pohledu rozhodujícího hráče, návštěvy
akcí, jejich Q, odhad hodnoty kořene a skutečný výsledek partie. Hodnota
kořene je průměr Q vážený návštěvami. Návštěvy zároveň rozlišují, které
akce mají Q podložené aspoň jednou simulací. Identifikátor partie a
rozhodnutí, fáze, tah a důvod odběru umožňují dát výřezům vlastní metriky.

Sběr kombinuje běžný vzorek na hráče s oddělenými vzorky pro zásobník,
soupeřův tah, první hlavní fázi, druhou hlavní fázi a konec tahu, boj a
menu s nejméně pěti akcemi. Ukládá i páry rozhodnutí před a po boji ve
stejném tahu. Tyto páry jsou pozorované průběhy. Pro kauzální label
odložitelnosti je potřeba simulovat alternativní posloupnost.

Historie má 16 veřejných údajů na hráče. Počítá oznámená seslání,
aktivace, země, útoky a bloky, pass na zásobníku a pass s dostupnými
zeměmi nebo manou podle fáze. U posledního passu uchovává tah a veřejně
viditelné zdroje po barvách. Tím se do vstupu dostane časování soupeřova
chování. Přítomnost konkrétní karty v nezveřejněné ruce se do tohoto
souhrnu nepromítá. Do počtů vstupují i vynucené passy.

Model čte historii ve sdíleném stavu pro policy i value. Nativní search
kopíruje veřejný souhrn skutečné partie do vzorkovaných světů a během
trajektorie přidává jen další pozorovatelné akce této větve. Export
`CARDPV05` používá vrstvy Deep Sets v2 a rozšířený nativní encoder.
Podporuje běžné dočasné změny statistik a klíčových slov, rozdělení
bojového poškození, řazení triggerů a výběr jejich cíle. Staré exporty
`CARDPV02` používají původní encoder. Rozepsaná seslání, některé vrstvené
efekty a další nepodporované volby mají nadále heuristický fallback.

## Spuštění z kořene repozitáře

Použij Python s NumPy a stejnou Python referenci jako v [návodu k tréninku](../../native/README.md#trénink-jednoho-deep-sets-v2-modelu).
Sběr i trénink používají stejné sestavení nativní knihovny.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release --target cards_native
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$run = 'Cards/benchmark_suite/training_data/runs/my-history-training'
$env:OPENBLAS_NUM_THREADS = '1'

& $python -B $train collect --output "$run/dataset" --teacher uct-uniform --games-per-matchup 500 --validation-games 50 --holdout-deck red --jobs 8 --worlds 4 --iterations 128 --depth 16

foreach ($method in 'history','no-history') {
    & $python -B $train train --data "$run/dataset" --checkpoint "$run/$method.npz" --model "$run/$method.pv" "--$method" --value-teacher-weight 0.5 --policy-q-weight 0.25 --q-temperature 0.25 --min-q-visits 2 --epochs 3 --hidden 24
    if ($LASTEXITCODE -ne 0) { throw "Trénink $method selhal." }
}

& $python -B Cards/tools/evaluate_native_prior.py --model "$run/history.pv" --baseline-model "$run/no-history.pv" --neural-value --holdout-deck red --pairs-per-matchup 50 --worlds 4 --iterations 128 --depth 16 --jobs 8 --output "$run/arena"
```

- `--holdout-deck red` vyhradí všechny dvojice s červeným ANB decklistem
  pro validaci. Duel pak používá jiné seedy na těchto dvojicích.
- `--tactical-per-seat 2` je výchozí kapacita každého dodatečného
  výřezu na hráče. Hodnota `0` ponechá běžný vzorek 3 pozic na hráče.
- `--teacher heuristic` zachová původní heuristický search jako učitele.
  `--teacher puct-greedy-32 --teacher-model CESTA.pv` použije předchozí
  model jako prior v searchi učitele. Pro čistou validaci na vyřazeném
  balíku musí být vyřazený i z tréninku případného učitelského checkpointu.
- Obě váhy cílů mají výchozí hodnotu 0. V příkladu tvoří Q softmax 25 %
  cíle policy a odhad učitele polovinu cíle value. Q softmax se zapne,
  když jsou k dispozici alespoň dvě akce s minimálním počtem návštěv.
- `--no-history` vynuluje stejných 16 vstupních polí pro každého hráče
  při tréninku i v searchi. Zbytek reprezentace včetně rozšířeného
  encoderu, příklady, cíle, pořadí tréninku a výběr epochy jsou stejné.
- `--legacy` při sběru vytváří původní formát. Staré shardy lze dál
  načíst s nulovými vahami nových cílů a exportem `CARDPV02`.

Validační soubory `*.metrics.json` vedle `.npz` uvádějí shodu policy s
návštěvami, chybu value vůči konci partie i ztráty vůči smíšeným cílům.
Vyhodnocují zvlášť zásobník, soupeřův tah, hlavní fáze, dvojice před a
po boji a široká menu. Aréna ukládá výsledek každé partie a počty
predikcí obou modelů.

## Větší běh s UCT a náhodnými rollouty

Učitel `uct-uniform` používá IS-MCTS s výběrem UCT už od úvodních voleb
včetně mulliganu. List dohrává rovnoměrně náhodnými akcemi z nativního
menu searchu. Výhra a prohra mají hodnoty +1 a −1. Remíza nebo dosažení
stropu 1 000 akcí má hodnotu 0. Při rekonstrukci historie vybírá mezi
kompatibilními soukromými volbami soupeře také rovnoměrně. Nativní menu
automatizuje běžnou manu, slučuje shodná zahrání zemí a vynechává vzdání.

Po rolloutu vrátí učitel změny do listu a po každé trajektorii vrátí
vzorkovaný svět na kořen. UCT při shodě používá stabilní pořadí menu.

Rozpočet je 512 trajektorií celkem přes osm světů, hloubka 16 a až osm
kroků na ustálení. Šest dvojic bez červeného ANB balíku dodá po 1 000
partiích. Čtyři dvojice s červeným dodají po 100 validačních partiích.
Model s veřejnou historií se trénuje tři epochy. Výstupy patří do
`runs/uct-uniform-512-6000/`.

Z kořene repozitáře po sestavení `cards_native`:

```powershell
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$run = 'Cards/benchmark_suite/training_data/runs/uct-uniform-512-6000'
$library = "$run/native-teacher.dll"
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Force $run | Out-Null
if (!(Test-Path $library)) {
    Copy-Item -LiteralPath 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll' -Destination $library
}

& $python -B $train collect --output "$run/dataset" --library $library --teacher uct-uniform --games-per-matchup 1000 --validation-games 100 --holdout-deck red --jobs 8 --worlds 8 --iterations 512 --depth 16
if ($LASTEXITCODE -ne 0) { throw 'Sběr selhal.' }

& $python -B $train train --data "$run/dataset" --library $library --checkpoint "$run/history.npz" --model "$run/history.pv" --history --value-teacher-weight 0.5 --policy-q-weight 0.25 --q-temperature 0.25 --min-q-visits 2 --epochs 3 --hidden 24
if ($LASTEXITCODE -ne 0) { throw 'Trénink selhal.' }
```

Po přerušení sběru stejný příkaz pokračuje od prvního chybějícího shardu.
Zachovej kopii DLL i parametry uvedené v manifestu datasetu. Hotový
export `history.pv` a validační výsledky `history.metrics.json` vzniknou
po dokončení tréninku.

Ověřovací sběr se stejným rozpočtem v `runs/uct-uniform-512-pilot/`
dokončil 12 tréninkových a 8 validačních partií bez opakování kvůli
limitu. V každé z 554 uložených pozic se návštěvy sečetly na 512 a
nativní engine načetl výsledný model.

### Aréna proti starému modelu a heuristice

Každé ze tří srovnání má 20 seedů pro každou z deseti dvojic ANB
decklistů. Na každém seedu se agenti prohodí, celkem tedy 400 partií
na srovnání. Všechny dvojice používají stejné seedy, 64 trajektorií
celkem přes čtyři světy, hloubku 16 a až osm kroků na ustálení.
Oba modely používají neuronový prior i hodnotu listu. Heuristický
IS-MCTS používá heuristický PUCT a materiálové hodnocení listu.

```powershell
$python = '.venv/Scripts/python.exe'
$tool = 'Cards/tools/evaluate_native_prior.py'
$training = 'Cards/benchmark_suite/training_data/runs/uct-uniform-512-6000'
$old = 'Cards/artifacts/native-training-anb-500/policy.pv'
$new = "$training/history.pv"
$run = 'Cards/benchmark_suite/training_data/runs/uct-uniform-vs-old-64-reproduction'
$env:OPENBLAS_NUM_THREADS = '1'
$settings = @('--library', "$training/native-teacher.dll", '--neural-value',
              '--pairs-per-matchup', '20', '--iterations', '64', '--worlds', '4',
              '--depth', '16', '--jobs', '8')

& $python -B $tool --model $old --output "$run/old-vs-heuristic" @settings
if ($LASTEXITCODE -ne 0) { throw 'Srovnání starého modelu s heuristikou selhalo.' }
& $python -B $tool --model $new --baseline-model $old --output "$run/new-vs-old" @settings
if ($LASTEXITCODE -ne 0) { throw 'Srovnání modelů selhalo.' }
& $python -B $tool --model $new --output "$run/new-vs-heuristic" @settings
if ($LASTEXITCODE -ne 0) { throw 'Srovnání nového modelu s heuristikou selhalo.' }
```

`games.jsonl` uchovává výsledky po partiích. `summary.json` uvádí skóre
s půlbodem za remízu a 95% bootstrapový interval přes páry seedů po
dvojicích balíků. Počty predikcí ověřují využití obou hlav v enginu.
Čtyři dvojice s červeným balíkem jsou vyřazené z tréninku nového modelu.
Starý model má tyto dvojice ve svém tréninkovém datasetu.

#### Výsledek běhu

Nový model od učitele `uct-uniform` trénoval na 164 361 pozicích z 6 000
partií. Export `history.pv` obsahuje první ze tří epoch, kterou vybrala
validace. Starý export je `native-training-anb-500/policy.pv`. Aréna
použila stejnou kopii DLL ve všech sériích. Všechny partie skončily na
výhru nebo remízu. Výstupy jsou v `runs/uct-uniform-vs-old-64/`.

| Srovnání | Výhry – prohry – remízy první strany | Skóre | 95% párovaný interval | Wall čas |
| --- | ---: | ---: | ---: | ---: |
| Nový vs. starý | 194 – 206 – 0 | 48,50 % | 45,00–52,00 % | 38,0 s |
| Nový vs. heuristika | 188 – 212 – 0 | 47,00 % | 43,75–50,25 % | 25,0 s |
| Starý vs. heuristika | 195 – 204 – 1 | 48,88 % | 45,63–52,00 % | 24,4 s |

Na stejných seedech proti heuristice vyšel rozdíl nového a starého
modelu −1,88 procentního bodu. Párovaný bootstrap rozdílu dal interval
−5,88 až +2,00 bodu. Na dvojicích s červeným balíkem vyhrál nový model
72 ze 160 proti starému a 67 ze 160 proti heuristice. Starý model proti
heuristice vyhrál 75 ze 160.

Proti heuristice měl nový model 1 446 623 neuronových priorů a 1 325 719
neuronových hodnot listu. Starý model měl 1 109 516 priorů a 1 016 042
hodnot. Podíl heuristických náhrad mezi zaznamenanými vyhodnoceními
klesl u prioru z 23,5 % na 0,45 % a u hodnoty listu z 18,7 % na 0,31 %.
Checkpointy se liší také encoderem, vstupem historie a tréninkovými
cíli, takže toto srovnání měří jejich výkon jako celku.

## Ověřovací běh

`runs/history-pipeline-final/` obsahuje 72 tréninkových partií s 2 093
pozicemi a 32 validačních partií s 963 pozicemi. V tréninku je 285 párů
před a po boji, ve validaci 128. Oba modely se trénovaly dvě epochy s 16
skrytými jednotkami. Červený ANB balík byl celý vyřazen z tréninku.

| Pilot | S historií | Bez historie |
| --- | ---: | ---: |
| Validační shoda s nejnavštěvovanější akcí | 63,3 % | 65,3 % |
| Validační MSE vůči konci partie | 0,878 | 0,885 |
| Výhry v přímé aréně z 16 | 7 | 9 |

Obě strany v aréně skutečně použily neuronový prior i value. Tento malý
běh ověřuje funkčnost zapojení. Výběr lepší reprezentace vyžaduje větší
tréninkový a testovací rozpočet. Pro reprodukci pilotu použij 12/8 partií
na dvojici, 32 trajektorií, čtyři světy, hloubku osm a dva páry na dvojici
v aréně. Jeden z exportů byl ověřen také jako učitel dalšího malého sběru.

Na shodných 6 665 kořenech z 72 replayovaných tréninkových partií přijímá
původní encoder 5 888 kořenů (88,3 %) a rozšířený 6 646 (99,7 %). V tomto
vzorku přibylo 758 dříve odmítnutých kořenů. Toto srovnání je v
`runs/history-pipeline-final/coverage/audit.json`.

## Učitel s volbou zdrojů many ve stromu

`--teacher uct-uniform-mana` přidává do stromu alternativní legální
platby. Vyhledávání používá uniformní rollout a terminální odměnu
stejně jako `uct-uniform`. V rolloutu provede cenu běžný automatický
platič a vynechá se sestavení platebních alternativ.

Generátor plateb používá pořadí zdrojů promíchané ze seedu. Široká
nabídka prioritních akcí zachovává `pass` a doplňuje náhodný výběr do
64 kandidátů. Strom si počítá hodnotu jednotlivých plateb. Při výběru
akce a v tréninkových datech se návštěvy všech plateb stejného kouzla
nebo schopnosti sčítají a Q se váží počtem návštěv. Hra pak provede
vybranou platbu. Encoder dál přijímá jeden záznam na kouzlo nebo
aktivaci s danými cíli a cenovou variantou.

Z kořene repozitáře.

```powershell
cmake --build --preset msvc-release --target cards_priority
$run = 'Cards/benchmark_suite/training_data/runs/uct-uniform-mana-512'
New-Item -ItemType Directory -Path $run
$library = "$run/native-teacher.dll"
Copy-Item Cards/artifacts/cpp-priority-build/Release/cards_priority.dll $library
& .venv/Scripts/python.exe -B Cards/tools/train_native.py collect --output "$run/dataset" --library $library --teacher uct-uniform-mana --games-per-matchup 1000 --validation-games 100 --holdout-deck red --jobs 8 --worlds 8 --iterations 512 --depth 16
```

Ověřovací sběr při 64 trajektoriích vytvořil 199 tréninkových a 124
validačních pozic z deseti partií. Audit přehrál šest tréninkových
partií ze stejné kopie DLL. Nativní test potvrzuje sloučení statistik
plateb za `Counterspell` a shodu počtů kroků i konců rolloutu s původním
`uct-uniform` na stejné pozici a seedu.

V pilotních 20 partiích při cíli 6 000 simulovaných voleb na hledání
vyšel výsledek 10:10 proti `uct-uniform`. Průměrná doba hledání při
souběhu dvou partií byla 6,79 ms oproti 6,21 ms. Takto malý běh
ověřuje zapojení a dává orientační cenu prohledávání plateb.

## Opponent-hand belief prototype

The native policy/value model supports 16 public history counters per player.
The search forwards these counters to the model inside sampled worlds,
including worlds admitted by replay. The `belief.py` experiment trains a
separate model that estimates the probability of at least one hidden copy
of each card definition in the opponent's hand.

The collector takes observations before in-game priority actions. Inputs
include the viewer's hand, revealed opponent cards, the unseen multiset
derived from the known deck list, phase, hand and library sizes, life, and
untapped lands and floating mana by color. The `summary` variant adds the
public counters. The `ordered` variant also reads up to 24 preceding public
actions. The actual hidden hand comes from self-play as a supervised label.
The model represents per-card probabilities. World sampling continues to
use the existing joint hand and library sampler.

From the repository root, collect and fit with these commands. Use a fresh
output path for each run.

```powershell
cmake --build --preset msvc-release --target cards_priority
$run = 'Cards/benchmark_suite/training_data/runs/hand-belief'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/belief.py collect --output "$run/dataset.npz" --teacher uct-uniform-mana --games 8 --validation-games 4 --positions 48 --jobs 4 --worlds 4 --iterations 64 --depth 16
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/belief.py train --data "$run/dataset.npz" --output "$run/models" --epochs 15
```

The game counts are per matchup. The evaluation uses separate games from
the same ten deck matchups. `metrics.json` contains log loss, Brier score,
10-bin calibration error, and paired bootstrap intervals over games. Metrics
cover card definitions with uncertain presence under the deck-count baseline.
The three `.npz` files contain the weights for `state`, `summary` and `ordered`.

In the pilot, 80 training games supplied 3,840 positions and 40 held-out
games supplied 1,920 positions. The UCT teacher used uniform rollouts and
searched alternative mana payments. Lower scores are better.

| Inputs | Log loss | Brier | Calibration error |
| --- | ---: | ---: | ---: |
| Uniform hand from remaining deck counts | 0.43593 | 0.13328 | 0.02484 |
| Current observation | 0.41741 | 0.13117 | 0.02439 |
| Current observation and public summary | 0.41209 | 0.12930 | 0.01812 |
| Current observation, summary and ordered events | 0.42086 | 0.13221 | 0.03036 |

The paired 95% interval for the summary's log-loss change relative to deck
counts was [−0.04001, −0.00752]. Relative to the same model with current
observation alone it was [−0.01041, +0.00012]. The ordered window increased
log loss relative to the summary by 0.00877, with an interval of
[+0.00451, +0.01325]. These are prediction results on familiar matchups.
They leave performance on other decks and the effect on play unmeasured.

## Schema 4 and iterative training

`--schema 4` collects the native tactical graphs, including argument parent
links, deck roles, live interactions and the existing public history. The
Python trainer updates the semantic, entity, relation and argument layers,
including the recursive argument weights. `CARDPV06` exports those weights and
the feature flags. Native games construct immutable deck profiles from the
configured deck lists and reuse profiles across games. The default exposes the
actor's own profile. `--open-lists` explicitly enables both profiles during
collection, evaluation, and console play. A standalone position imported
without deck context encodes missing profiles as unknown.

Each visible card's abilities also have their own semantic bundles and
card-to-ability relations. This preserves the association between an ability's
trigger and its effects. Native inference precomputes the static embeddings
on model load. To verify the generated ability catalog against the Python
reference, run `Cards/tools/generate_ability_bundles.py --check` from the
repository root. For feature ablations use `collect --no-deck-features` or
`--no-live-features` with the same teacher and seeds. `train --no-history`
removes the public counters from training and sets the matching native flag.

Run the following from the repository root with the usual Python reference
and NumPy. Bootstrap with the uniform-rollout teacher, or pass an existing
policy/value export as `--initial-model` to skip bootstrap.

```powershell
cmake --build --preset msvc-release --target cards_native
$python = '.venv/Scripts/python.exe'
$run = 'Cards/benchmark_suite/training_data/runs/schema4-learning'
& $python -B Cards/tools/train_native.py collect --output "$run/bootstrap-data" --schema 4 --open-lists --teacher uct-uniform-mana --holdout-deck red --seed 9000000 --games-per-matchup 100 --validation-games 20 --worlds 8 --iterations 512 --depth 16 --jobs 4
& $python -B Cards/tools/train_native.py train --data "$run/bootstrap-data" --checkpoint "$run/bootstrap.npz" --model "$run/bootstrap.pv" --epochs 8 --patience 2
& $python -B Cards/native/checks/check_tactical_training.py --checkpoint "$run/bootstrap.npz" --model "$run/bootstrap.pv"
& $python -B Cards/tools/learn_native.py --initial-model "$run/bootstrap.pv" --initial-checkpoint "$run/bootstrap.npz" --output "$run/cycle" --schema 4 --open-lists --holdout-deck red --generations 5 --stop-after 2 --games 50 --validation-games 10 --teacher-iterations 512 --worlds 8 --depth 16 --arena-iterations 128 --pairs 50 --jobs 4
```

Learned self-play defaults to PUCT with neural prior and neural leaf value.
Each generation trains on its new data and up to two previous training splits.
Fitting saves the best validation epoch and stops after the configured patience.
The paired arena evaluates the candidate against the incumbent on fresh seeds.
Promotion requires enough complete pairs, a paired score of at least 55% by
default, and a one-sided paired sign test over non-tied seed pairs. The runner
divides its `--alpha` error budget over the planned generations. The bootstrap
interval printed in the arena report is descriptive. `--arena-clock-ms` uses
the same cooperative search deadline for both sides, with the iteration
budget as a cap.

For a separate unseen-card experiment, use `--holdout-card 'Unsummon'`
in place of `--holdout-deck` during both bootstrap and the generation run.
It excludes every matchup containing that card from the training and replay
splits. The arena uses fresh seeds on the reserved matchups.

`cycle/state.json` identifies the current teacher and records every promotion
decision. Promotion updates that manifest atomically and the next generation
uses the recorded `.pv` file. The command can be resumed with the same options.
Completed stages are reused, and an interrupted fit or arena starts a fresh
attempt. The loop ends at the generation cap or after `--stop-after`
consecutive generations without a promotion.

The smoke check compared a trained export against Python over 40 live
positions in two matchups and both visibility modes. The largest prediction
difference was `8.05e-16`. A two-generation run exercised replay data, validation
patience, a timed paired arena, and resuming a finished run. Four pairs in
each generation were enough to check the workflow. A controlled promotion
test verified that the next generation used the promoted path.

A small inference benchmark used the same 20 supported menus from the
first five turns of white/red and blue/green, seed 527, with both deck lists
open. Both models used eight hidden units and public history. After one
warm-up, each measurement averaged 32 calls to the native prediction API,
including feature encoding. Median time was 13.7 µs for schema 2 and
236.6 µs for schema 4. The median paired ratio was 16.45×. This measures
prediction cost on those positions. Full-search strength at equal time
still needs a larger arena run.

## Native encoder reuse

Inference caches the projected deck entities and relations for each model and
immutable permitted deck profile. It also caches the deck summary and row
counts. The forward pass adds those embeddings in the original row order and
combines counts before normalization. The first prototype pre-summed each
deck and changed a PUCT trace despite agreement within `1e-15` on individual
predictions. Keeping the original addition order preserves those near ties.
Each search also reuses the capacity of its encoder and neural scratch buffers.
The feature visitor used for training still emits the full feature graph.

Measurements used the same exported schema 4 checkpoint, seed 527, two
matchups, up to 14 turns, 16 trajectories, two worlds and depth eight. The
benchmark checked prediction outputs, actions and search work across builds.
It compared 109 menus in either visibility mode, 218 neural searches with
both lists open and 131 with closed lists. Open-list measurements were run
in both build orders. The PUCT measure is the median neural search duration.

| Visibility | Version | Policy + value | Value only | PUCT |
| --- | --- | ---: | ---: | ---: |
| Open lists | Baseline | 235–265 µs | 203–210 µs | 19.34–19.58 ms |
| Open lists | Cached deck and scratch | 140–150 µs | 122–130 µs | 7.14–7.19 ms |
| Closed lists | Baseline | 162 µs | 148 µs | 10.40 ms |
| Closed lists | Cached deck and scratch | 134 µs | 119 µs | 6.15 ms |

A separate open-list run isolated buffer reuse. It compared the original
library, a build that recreated its inference workspace on each prediction,
and the final build that reused the workspace within each search. All three
matched on predictions, actions and search work.

| Version | Policy + value | Value only | PUCT |
| --- | ---: | ---: | ---: |
| Baseline | 254 µs | 224 µs | 19.01 ms |
| Cached deck embeddings only | 142 µs | 127 µs | 10.00 ms |
| Cached deck embeddings and scratch | 136 µs | 123 µs | 7.31 ms |

In 106 encodable open-list positions with live requirements, the median
position contained 72 requirement rows and only 3.37% of the columns across
those rows were nonzero. That measures the remaining dense live feature
materialization after separating the static deck work.

From the repository root, compare a saved pre-change library with the current
build. Add `--closed-lists` to limit the model to its own deck profile.

```powershell
$runs = 'Cards/benchmark_suite/training_data/runs'
$baseline = "$runs/schema4-static-pool-20261210/baseline.dll"
$current = 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll'
$model = "$runs/schema4-final-smoke-20261210/model.pv"
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/encoder_cost.py --model $model --library $baseline --library $current
```

## Sparse live requirement relations

Native inference stores the nonzero columns of live requirement rows in a
contiguous buffer. The encoder merges each recipe with runtime overrides in
column order, including overrides that clear a value. The forward pass reads
these columns in that order, then reads the two dense endpoint embeddings.
It accumulates relations in the original order. The visitor expands the
requirement rows for training, preserving the existing feature layout.

The paired benchmark compares the dense feature bytes, policy logits, leaf
values, selected actions and search work across builds. It uses the same
seed, deck pairings and checkpoint as the previous section. On the 109-menu
sample, the search medians were 11.28 → 7.81 ms with open lists and
8.51 → 4.91 ms with closed lists. These are measurements from two matchups
at 16 trajectories. Two complete open-list games also matched across builds.
Across two build orders, wall throughput was 464 → 802 and 676 → 1,087
trajectories per second. The second order also measured process CPU throughput
at 678 → 1,089 trajectories per CPU-second. All ten selected CTest checks
passed. The previously reproduced Python/C++ cleanup comparison was excluded.

The phase profile compared dense and sparse layouts inside the same build,
alternating order and reusing a warmed workspace. Allocation counts and
bytes cover capacity growth of the relation values and sparse feature and
row buffers during the initial cold prediction. They are separate from
whole-process memory usage.

| Median over 106 menus with live requirements | Dense | Sparse |
| --- | ---: | ---: |
| Feature construction | 32.4 µs | 33.6 µs |
| Neural forward pass | 85.7 µs | 52.3 µs |
| Requirement payload | 175,680 B | 13,536 B |
| Cold relation-buffer allocations | 12 | 11 |
| Bytes allocated during cold growth | 836,448 B | 258,264 B |

Tactical argument rows had 2.49% nonzero columns in this sample. The
standalone prediction API starts a fresh workspace for every call. PUCT
keeps its workspace throughout a search. This difference is also relevant
when interpreting the earlier buffer-reuse timing.

```powershell
$runs = 'Cards/benchmark_suite/training_data/runs'
$baseline = "$runs/schema4-sparse-requirements-20261210/baseline.dll"
$current = 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll'
$model = "$runs/schema4-final-smoke-20261210/model.pv"
$bench = 'Cards/benchmark_suite/training_data/encoder_cost.py'
$python = '.venv/Scripts/python.exe'
& $python -B $bench --model $model --library $baseline --library $current
& $python -B $bench --model $model --library $current --library $baseline --closed-lists
& $python -B $bench --model $model --library $current --profile-requirements
& $python -B $bench --model $model --library $current --library $baseline --turns 100 --repeats 8
```

## Opponent behavior and diverse training

`--opponent-features` enables a schema-4 profile derived from the opponent's
public actions in the current game. The existing deck and history features
complement it. The opponent row carries proportions of observed casts,
activations and land plays, an attack share among combat actions, pass
patterns and bounded counts for how much evidence has accumulated. The
proportions shrink towards zero with little evidence. An open-mana pass
describes what happened with visibly available resources. It does not show
whether the player could cast a spell. The profile starts at zero and
contains no agent identifier or private observations. The same code builds
the features during collection and inference. Older exports retain their
original encoding. `train --no-history` masks both history and the profile.

`--opponent NAME:WEIGHT` rotates opponents over a deterministic schedule.
`teacher` means same-teacher self-play and supplies labels for both seats.
Other entries supply only the teacher's decision targets, along with terminal
outcomes from the whole game. Mixed games balance the teacher's seat and
starting player over repeated appearances. The shard records the matchup
assignment by game seed. The packed audit verifies label ownership and can
replay those assignments. An `uct-uniform-mana` entry enables explicit
mana actions for the entire match, including the teacher's seat.

The first population used weights 7:1:1:1 for teacher self-play, Modular,
heuristic PUCT and UCT-uniform with explicit payments. These are game
weights. The contribution to training examples also depends on the number
of teacher seats and eligible decisions per game. For a fixed archived
opponent, the collector accepts `--opponent puct-checkpoint:1
--opponent-model PATH`. In the generation runner `puct-checkpoint` uses that
generation's incumbent. To evaluate generalization, reserve additional
checkpoints and external agents for the arena.

### Teacher budget diagnostic

The native benchmark uses 38 tactical checkpoints and four seeds per
checkpoint. Each trial uses the same UCT-uniform policy. The reference
employs 2,048 trajectories, 16 worlds and depth 32. Agreement with the
reference measures consistency. Expected actions are the separate tactical
labels. Seeds within a checkpoint are repeated measurements.

| Trajectories / worlds / depth | Expected action | Reference agreement | Mean search | Mean advances |
| --- | ---: | ---: | ---: | ---: |
| 128 / 4 / 16 | 67 / 152 | 143 / 152 | 2.24 ms | 14,801 |
| 512 / 4 / 16 | 71 / 152 | 147 / 152 | 8.86 ms | 59,339 |
| 512 / 8 / 16 | 71 / 152 | 147 / 152 | 8.87 ms | 59,395 |
| 512 / 8 / 32 | 67 / 152 | 143 / 152 | 10.77 ms | 58,720 |

The reference picked the expected action on 74 of the 152 trials. All
trial searches admitted the requested worlds. Use 128 / 4 / 16 for a cheap
pilot. The [full-game budget screen](#uct-uniform-teacher-budgets-in-complete-games)
below compares strength and cost between those settings and covers a
wider range of worlds and depths.

```powershell
cmake --build --preset msvc-release
$python = '.venv/Scripts/python.exe'
$run = 'Cards/benchmark_suite/training_data/runs/opponent-population-20261210'
New-Item -ItemType Directory -Force $run | Out-Null
& 'Cards/artifacts/cpp-priority-build/Release/cards_tactical_benchmark.exe' --teacher-budgets |
    Set-Content -Encoding utf8 "$run/teacher-budgets.csv"

& $python -B Cards/tools/learn_native.py --output "$run/pilot" --schema 4 --opponent-features --open-lists `
    --teacher uct-uniform --opponent teacher:7 --opponent modular:1 --opponent puct-heuristic:1 `
    --opponent uct-uniform-mana:1 --holdout-deck red --generations 2 --stop-after 2 `
    --games 5 --validation-games 2 --teacher-iterations 128 --worlds 4 --depth 16 `
    --arena-iterations 64 --pairs 1 --min-pairs 4 --hidden 16 --epochs 3 --jobs 2
```

Supply a fresh output directory for a new experiment. Omitting
`--initial-model` archives the random starting weights and native export.
Every completed fit retains the candidate checkpoint, native model and
learning metrics even when the arena retains the incumbent. Keep the whole
run directory for write-ups, including the data manifests and arena results.
`state.json` records each candidate's hashes, the gate decision and the
current incumbent. A fixed UCT teacher keeps generating policy targets
regardless of the promotion result. With `--teacher puct-neural`, a promoted
incumbent supplies the next generation's search prior and value.

The pilot used both public decklists and held red out of fitting. Each
generation collected 30 training games (21 self-play, three per other
opponent) and eight validation games. The new training shards contain
736 and 726 positions, respectively. Generation 2 also replayed the 736
training examples from generation 1. One generation-2 game reached a
match limit and was retried with a recorded replacement seed. The two
audits checked teacher-seat ownership and replayed six games per
generation. The run directory also contains the DLL matching the recorded
collection hash.

| Candidate | Wins vs. random initialization | Paired sign-test p | Gate |
| --- | ---: | ---: | --- |
| Generation 1 | 8 / 8 | 0.0625 | Incumbent retained |
| Generation 2 | 7 / 8 | 0.125 | Incumbent retained |

Both arenas used PUCT with the model's prior and leaf value at 64 / 4 / 16.
Each had four independent seed pairs, one per reserved red matchup. A
perfect sweep gives a one-sided sign-test p of 0.0625, above the 0.025
threshold budgeted per generation. This arena checks that the models can
play the reserved matchups and that the gate preserves the checkpoints.
It does not compare the two trained generations directly or isolate the
effect of opponent conditioning.

### Experimental controls

- For the UCT bootstrap baseline, use `--teacher uct-uniform` with no
  opponent weights. Compare self-play and population training using the
  same budgets and seeds. Run each with and without `--opponent-features`
  to distinguish the effect of diverse positions from the effect of
  conditioning the network.
- For an AlphaZero-style control, omit the initial weights and use
  `--teacher puct-neural --latest-self-play` with no opponent weights.
  Each generation uses the latest fitted policy and value on both sides.
  The arena separately decides whether to promote the candidate for
  deployment. Fixed UCT labels are search distillation. Mixed play changes
  the positions and outcomes the learner sees.
- Magarena and XMage can be played through the external duel tools on
  supported decks. Their shared bridge currently accepts schema-2 models.
  To evaluate these schema-4 candidates with their opponent profile, the
  bridge needs to supply public history and deck context. For labeled
  training, it also needs to record verified legal actions and terminal
  outcomes. MageZero uses deck-specific policies and a modified XMage
  runtime. Evaluation requires a compatible policy, runtime, deck and
  request mapping.

## AlphaZero-style self-play pilot

The pilot starts with random schema-4 weights. It learns the teacher's
root visit distribution and the eventual game outcome. Both seats use
the same PUCT network for priors and leaf values. The latest candidate
generates the next dataset and warm-starts the fit. `state.json` records
it as `self_play_teacher`, separately from the arena-gated incumbent in
`teacher`. Each generation records the exact model used to generate
its games. This control uses Cards' IS-MCTS, reservoir sampling and
standard root move selection. It has no additional Dirichlet root noise
or temperature-based move sampling.

From the repository root, use a fresh output directory for a new run.

```powershell
$python = '.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$run = 'Cards/benchmark_suite/training_data/runs/alphazero-self-play-20261210'
New-Item -ItemType Directory -Force $run | Out-Null
Copy-Item -LiteralPath 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll' -Destination "$run/cards_priority.dll"
& $python -B Cards/tools/learn_native.py --output "$run/pilot" --library "$run/cards_priority.dll" `
    --schema 4 --opponent-features --open-lists --teacher puct-neural --latest-self-play --holdout-deck red `
    --generations 2 --games 2 --validation-games 1 --teacher-iterations 16 --worlds 4 --depth 8 `
    --arena-iterations 128 --arena-clock-ms 3 --pairs 2 --min-pairs 8 --hidden 16 --epochs 2 --jobs 2 --seed 71000000
```

For teacher selection, compare the students over complete games with
fresh paired seeds and swapped seats. Keep training compute, model
capacity and data splits comparable across teachers. Evaluate the
students at a common per-decision deadline. Track completed pairs,
coverage by matchup, and actual search work since the deadline is
cooperative and both models have an iteration cap. Reserve opponents
and decks for evaluation. Tactical positions can then explain where a
student gains or loses, including specific failures that an aggregate
win rate will hide.

The pilot produced 332 and 333 new training examples from 12 training
games per generation. Generation 2 used the generation-1 checkpoint
for data collection and replayed the 332 earlier examples. The internal
arena gave the candidates 10/16 and 12/16 wins against the random
starting network at 3 ms. Both deployment gates retained the incumbent.

The follow-up arena used 32 fresh seed pairs (64 games) per candidate
across the four withheld red matchups. Both agents used priors and leaf
values at a cooperative 10 ms deadline, 128 iteration cap, four worlds
and depth 16. The opponent was generation 1 from the UCT-uniform
population pilot. All seed pairs completed.

| Self-play candidate | Wins vs. UCT-trained student | Seed pairs won / split / lost | Completed trajectories, candidate / opponent |
| --- | ---: | ---: | ---: |
| Generation 1 | 2 / 64 | 0 / 2 / 30 | 44,561 / 57,865 |
| Generation 2 | 6 / 64 | 0 / 6 / 26 | 45,738 / 63,713 |

This ranks the archived checkpoints at the specified evaluation budget.
The UCT-trained student received 30 training games and 128 trajectories
per teacher search. The self-play run used 12 new games per generation
and 16 trajectories per teacher search. Equal evaluation deadlines
leave these training differences in place.

```powershell
$az = Get-Content "$run/pilot/state.json" -Raw | ConvertFrom-Json
$previous = 'Cards/benchmark_suite/training_data/runs/opponent-population-20261210/pilot/state.json'
$uctModel = (Get-Content $previous -Raw | ConvertFrom-Json).generations[0].candidate.model
foreach ($gen in $az.generations) {
    & $python -B Cards/tools/evaluate_native_prior.py --model $gen.candidate.model --baseline-model $uctModel `
        --library "$run/cards_priority.dll" --output "$run/vs-uct-g$($gen.number)" --holdout-deck red `
        --open-lists --neural-value --clock-ms 10 --iterations 128 --worlds 4 --depth 16 `
        --pairs-per-matchup 8 --seed 287000003 --jobs 2
}
```

## UCT-uniform teacher budgets in complete games

The arena compares different search settings for the same UCT-uniform
backend. Both seats use uniform terminal rollouts and no network.
`uct-pool` is the candidate alias for the same backend as `uct-uniform`.
Depth is the tree search setting. The terminal rollout still plays
past the tree frontier. Settlement stays at eight for every trial.

Use `--training-search` to benchmark the root-statistics match path
that produces the training targets. Ordinary matches can group combat
choices into a plan. The UCT-uniform collector requests root statistics
and uses the ungrouped combat path. On the same seed this can change the
game result. Five spot checks reproduced their outcomes, final turns
and search work with the training API after enabling `--training-search`.

The screen changes one setting at a time around 128 trajectories,
four worlds and depth 16. It uses all ten distinct pairings of the five
ANB starter decks, six seeds per matchup and two games per seed with
the agents swapped. Each pair preserves the deck order, seed and
starting seat. Both sides see the decklists. There is no search
deadline, so game strength and time per search can be compared at each
fixed configuration. The paired score counts a draw as half a point
and uses pairs where both games finished. The raw log retains games
that reach a turn or decision limit. Timing reflects the arena's
parallel workload.

```powershell
$python = '.venv/Scripts/python.exe'
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$run = 'Cards/benchmark_suite/training_data/runs/uct-teacher-budget-20261210'
New-Item -ItemType Directory -Force $run | Out-Null
Copy-Item -LiteralPath 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll' -Destination "$run/cards_priority.dll"
$base = @('--library', "$run/cards_priority.dll", '--baseline', 'uct-uniform', '--variants', 'uct-pool',
    '--training-search', '--open-lists', '--iterations', '128', '--worlds', '4', '--depth', '16',
    '--seeds', '6', '--seed', '412200003', '--jobs', '8')
$screen = @(@(256, 4, 16), @(128, 8, 16), @(128, 4, 8), @(512, 4, 16),
    @(64, 4, 16), @(128, 2, 16), @(128, 16, 16), @(128, 4, 32))
foreach ($trial in $screen) {
    & $python -B $bench matches @base --candidate-iterations $trial[0] --candidate-worlds $trial[1] `
        --candidate-depth $trial[2] --output "$run/collector-$($trial -join '-')"
    if ($LASTEXITCODE -ne 0) { throw "Teacher budget comparison failed: $trial" }
}
```

The depth follow-up uses fresh seed blocks. The first comparison
repeats depth 8 versus 16 at 128 trajectories. The second keeps depth 8
and doubles the trajectories. The third compares depths directly at
256 trajectories. These games were scheduled alongside part of the screen.
Use completed simulator advances for the follow-up cost comparison.

```powershell
$common = @('--library', "$run/cards_priority.dll", '--baseline', 'uct-uniform', '--variants', 'uct-pool',
    '--training-search', '--open-lists', '--worlds', '4')
$repeat = @('--iterations', '128', '--seeds', '8', '--seed', '412300003', '--jobs', '4')
& $python -B $bench matches @common @repeat --depth 16 --candidate-depth 8 --output "$run/confirm-depth8"
& $python -B $bench matches @common @repeat --depth 8 --candidate-iterations 256 --output "$run/confirm-256-depth8"
& $python -B $bench matches @common --iterations 256 --depth 16 --candidate-depth 8 --seeds 5 --seed 412400003 `
    --jobs 3 --output "$run/confirm-depth8-at256"
```

### Results and teacher setting

| Candidate trajectories / worlds / depth | Score vs. 128 / 4 / 16 | 95% paired interval | Completed pairs | Advances per search vs. baseline |
| --- | ---: | ---: | ---: | ---: |
| 64 / 4 / 16 | 34.5% | 27.6–41.4% | 58 / 60 | 0.57× |
| 256 / 4 / 16 | 56.1% | 50.9–61.4% | 57 / 60 | 1.79× |
| 512 / 4 / 16 | 59.6% | 54.2–65.0% | 60 / 60 | 3.58× |
| 128 / 2 / 16 | 46.7% | 41.7–51.7% | 60 / 60 | 0.97× |
| 128 / 8 / 16 | 48.3% | 41.5–55.1% | 59 / 60 | 0.94× |
| 128 / 16 / 16 | 51.7% | 44.1–59.3% | 59 / 60 | 0.97× |
| 128 / 4 / 8 | 55.9% | 50.0–61.9% | 59 / 60 | 0.94× |
| 128 / 4 / 32 | 50.0% | 43.3–55.8% | 60 / 60 | 1.03× |

| Fresh-seed comparison | Candidate score | 95% paired interval | Completed pairs | Advances per search vs. opponent |
| --- | ---: | ---: | ---: | ---: |
| 128 / 4 / 8 vs. 128 / 4 / 16 | 53.2% | 47.5–58.9% | 79 / 80 | 0.98× |
| 256 / 4 / 8 vs. 128 / 4 / 8 | 57.7% | 52.6–62.8% | 78 / 80 | 1.84× |
| 256 / 4 / 8 vs. 256 / 4 / 16 | 50.0% | 43.0–57.0% | 50 / 50 | 0.97× |

The 1,380 scheduled games produced 679 complete seed pairs out of 690.
Intervals resample seed pairs within each deck matchup. Mean search
wall time at depth 16 was about 1.87× the baseline for 256 trajectories
and 3.77× for 512. Across the 57 complete seeds shared by those two
comparisons, 512 gained 3.9 percentage points against the common
baseline (95% paired interval −2.6 to +10.1 points). This measures the
increment against the common baseline. There was no direct match
between 256 and 512.

Use **256 trajectories, four worlds and depth 8** for the next routine
UCT-uniform collection run. Doubling trajectories improved the score at
both measured depths. Depth 8 tied depth 16 directly at 256 trajectories
while performing slightly fewer advances. Changing the number of worlds
at 128 trajectories did not produce a clear improvement. This is a
strength/cost choice over the tested settings. Student strength after
distillation remains a separate measurement.

### Higher-budget comparison

The candidate uses exactly 1,028 trajectories, 16 worlds and depth 32.
The opponent uses the recommended 256 trajectories, four worlds and
depth 8. The comparison uses four fresh seeds for each of the ten deck
matchups and swaps the agents for the second game of each seed pair.

```powershell
& $python -B $bench matches @common --iterations 256 --depth 8 `
    --candidate-iterations 1028 --candidate-worlds 16 --candidate-depth 32 `
    --seeds 4 --seed 412500003 --jobs 8 --output "$run/1028-16-32-vs-256-4-8"
```

The candidate won 47 games and lost 33. All 40 seed pairs finished.
The paired score was 58.75% (95% interval 50.0–67.5%). The candidate
won both games in 12 pairs, lost both in five and split 23.

| Average per search | 1,028 / 16 / 32 | 256 / 4 / 8 | Candidate / baseline |
| --- | ---: | ---: | ---: |
| Simulator advances | 267,601 | 67,657 | 3.96× |
| Wall time with eight workers | 157.84 ms | 34.80 ms | 4.54× |

This measures the effect of changing all three settings together on
the teacher's play. The game result does not measure student strength
after training at equal data-generation cost.

## Final-leaf neural self-play with exploration

The collector assigns outcomes from the acting player's seat. A rules
draw scores zero. By default, collection discards games at the turn or
decision limit and retries with a new seed. The `--turn-limit` and
`--decision-limit` options configure those limits. With `--cutoff-value`,
collection keeps capped games and assigns the chosen value to both seats.
Value targets use
the game outcome by default. Root Q values and the root estimate remain
in the shard for analysis or opt-in target blending. The default policy
target normalizes root visits, equivalent to a target temperature of one.
The collector retains a stratified sample of encodable decisions with
root action coverage.

Use `--teacher puct-final-neural` for one neural evaluation at the final
nonterminal leaf. Terminal values come from the rules. Material value is
the fallback if the encoder cannot score a leaf. Nodes use the deciding
player to sign the backed-up value. Search samples hidden information
through the existing history and visibility rules. For evaluation with
the same search, pass `--neural-value --final-neural-value`.

The self-play settings mix root Dirichlet noise into the legal menu
using a total concentration divided among its actions. The move
temperature samples the committed action from visits through the
configured turn. Both options apply to the learning seat in mixed games
and to both seats in self-play. Pregame, forced choices, validation
collection and the arena use ordinary move selection. The resulting
visits remain the policy target regardless of the sampled move.

`--replay-capacity` limits positions used for fitting across the current
dataset and the previous generations selected by `--replay-generations`.
It samples reproducibly across deck pairings, turn ranges and opponent
types. Shards and checkpoints remain in the run archive. The fit metrics
record the active position count. `--arena-reference-model` adds a fixed
trained checkpoint to the promotion gate. From-scratch runs using
`puct-final-neural` need a trained reference to promote a candidate.
With `--latest-self-play`, the latest fit drives the next generation
independently of promotion.

### Reproduce the two-generation integration pilot

From the repository root, build the release DLL and use a fresh run
directory for an independent replication. This pilot uses a schema-4
student and a frozen schema-2 reference trained on 6,000 games with
UCT-uniform at 512 trajectories, eight worlds and depth 16.

```powershell
$python = '.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$runs = 'Cards/benchmark_suite/training_data/runs'
$run = "$runs/alphazero-exploration-20261211"
New-Item -ItemType Directory -Force $run | Out-Null
Copy-Item -LiteralPath 'Cards/artifacts/cpp-priority-build/Release/cards_priority.dll' -Destination "$run/cards_priority.dll"
& $python -B Cards/tools/learn_native.py --output "$run/pilot" --library "$run/cards_priority.dll" `
    --teacher puct-final-neural --latest-self-play --schema 4 --opponent-features --open-lists --holdout-deck red `
    --generations 2 --games 2 --validation-games 1 --teacher-iterations 24 --worlds 4 --depth 8 `
    --arena-iterations 128 --arena-clock-ms 4 --pairs 2 --min-pairs 8 --hidden 16 --epochs 2 --jobs 2 --seed 87250000 `
    --root-noise 0.2 --root-concentration 6 --move-temperature 1 --temperature-turns 6 --replay-capacity 220 `
    --arena-reference-model "$runs/uct-uniform-512-6000/history.pv"
```

The same runner supports the three training branches. Use `uct-uniform`
without exploration for fixed distillation. Use `puct-final-neural`
with `--initial-model` and matching `--initial-checkpoint` for UCT
bootstrap, and omit those two flags for training from scratch. Keep the
evaluation references, deck split and play budget fixed when comparing
the branches. Count the cost of bootstrap games in the compute budget.

## Scaling self-play from scratch

This staged run plans 1,002 training games before its first update and
252 per update afterward. Red stays out of all training matchups and
is reserved for validation games and the arena. The starting network
has width 32, a 200,000-position replay capacity and a search budget of
128 trajectories, four worlds and depth 16. The same seed block and
model hashes are recorded when the collector resumes.

The latest fitted network continues to supply self-play data.
The best checkpoint is tracked independently through the paired arena
against the previous best. The fixed trained reference also gates
deployment. The run manifest records all three roles.

The collector writes atomic shards and records each completed or
discarded game attempt in its shard. `collection.json` reports turn
and decision limits by matchup, completion rate, average turns in
completed games, and trajectories per worker CPU-second. The material
fallback fraction covers searched roots reported to the training
observer. Compare `observed_roots` with `searches` to see its coverage.
Fit reports record training policy and value losses, validation policy
and value losses, policy entropy, root-visit entropy, KL divergence
from visits to policy, and expected-score reliability bins.

The first pass below collects 102 of the planned 1,002 training games.
Repeat it to resume in six-shard increments. Omit
`--collection-shards-per-pass` to collect the remaining shards in one pass.
Use `--pause-after-generation 1` to stop after the first fitted model and
both arena results are saved. Remove the pause option to resume the same
20-generation run. The fit begins once all training and validation shards
for the generation are present.

```powershell
$runs = 'Cards/benchmark_suite/training_data/runs'
$run = "$runs/alphazero-scale-a-20261211"
New-Item -ItemType Directory -Force $run | Out-Null
if (-not (Test-Path "$run/cards_priority.dll")) {
    Copy-Item -LiteralPath "$runs/alphazero-exploration-20261211/cards_priority.dll" -Destination "$run/cards_priority.dll"
}
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& .venv/Scripts/python.exe -B Cards/tools/learn_native.py --output "$run" --library "$run/cards_priority.dll" `
    --teacher puct-final-neural --latest-self-play --schema 4 --opponent-features --open-lists --holdout-deck red `
    --generations 20 --initial-games 167 --games 42 --validation-games 10 --shard-size 17 `
    --collection-shards-per-pass 6 --collection-diagnostics --teacher-iterations 128 --worlds 4 --depth 16 `
    --arena-iterations 128 --arena-clock-ms 10 --pairs 25 --min-pairs 80 --hidden 32 --epochs 4 --jobs 6 `
    --seed 90250000 --root-noise 0.2 --root-concentration 6 --move-temperature 1 --temperature-turns 6 `
    --replay-capacity 200000 --replay-generations 20 --arena-reference-model "$runs/uct-uniform-512-6000/history.pv"
```

### Red–white validation collection

Held-out validation games generate positions and outcome labels by playing
both seats with the same model and fixed search budget as training. They
use red decks and disable root noise and visit-based move sampling. The
10 ms arena clock applies after fitting. Collection plays all games in a
single matchup shard in order, so the final shard can leave one worker
busy after the rest of the pool has finished.

| Saved attempts | Games | Combined worker CPU | Median CPU per game | Median turns |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,002 | 371.8 min | 14.09 s | 21 |
| Other held-out matchups | 30 | 11.7 min | 15.95 s | 19.5 |
| Red–white diagnostic replay | 9 | 96.1 min | 465.92 s | 36 |

Two bounded traces on red–white seed `95250001` used the pinned library,
initial model and budget of 128 trajectories, four worlds and depth 16.
They stopped after turn 25. Median native search time was 172 ms through
turn 12 and 854 ms afterward. The slowest decision offered two attack
choices and took 2.609 s. It ran 1,553 policy evaluations, 128 leaf
evaluations, 2,840 simulator advances and 16 history replay advances.

The second trace reproduced that decision and profiled inference on its
root. Policy feature construction and forward propagation took 0.242 and
1.277 ms per call. The value-only path took 0.243 and 1.275 ms. Applying
those root timings to the tree's evaluation counts gives 2.55 s as an
estimate of inference cost. Positions and menus inside the tree can have
different costs. The raw traces are in the run folder as
`validation-seed-95250001-decisions.jsonl` and
`validation-seed-95250001-inference.jsonl`.

The collection and its parallel replay were stopped on request. The
1,002 training games and 39 complete held-out games are archived. Nine
red–white results are in `validation-recovery/game-*.npz` and the remaining
30 are in the original dataset. The final game was interrupted and the
first model update was pending.

A separate Release build adds timers around inference inside the tree
and around initial world preparation. It matched all 606 logged decisions
and work records from the pinned build through turn 25. The 114 timed
searches spent 65.167 s on neural policy inference, 13.812 s on neural
leaf inference, 0.025 s on world preparation, and 0.794 s on the rest of
the native search. That puts 81.7% in policy and 17.3% in leaf inference.
The slowest attack choice spent 2.194 of 2.427 s on policy inference.
See `validation-seed-95250001-search-profile.log` in the run folder.

The bounded comparison uses the original DLL, initial model, open lists
and the original search budget for every game. It compares white–red and
white–blue at the same two seeds and starting seats. Each game plays up
to 24 turns. The observer records the search work and game cost with
no fitting or feature export. The four settings isolate Dirichlet root
noise, sampling moves from visits through turn six, and both together.

| Exploration | White–red CPU, s | White–red games at turn limit | White–blue CPU, s | White–blue games at turn limit |
| --- | ---: | ---: | ---: | ---: |
| Validation settings | 99.88 | 2/2 | 31.56 | 0/2 |
| Root noise only | 61.47 | 1/2 | 33.28 | 1/2 |
| Early move sampling only | 122.42 | 2/2 | 25.39 | 1/2 |
| Training settings | 31.23 | 0/2 | 25.25 | 1/2 |

Both white–red games finished at turn 18 under the training settings.
Without exploration, they reached the cap and used 24,704 trajectories
compared with 17,792 under the training settings. CPU time per trajectory
also increased from 1.76 ms to 4.04 ms. The two seeds were selected after
the slow matchup was identified. These comparisons describe those game
paths and do not estimate the effect across a fresh sample of games.
All sixteen traces are in `validation-cost-ablation`.

```powershell
$run = 'Cards/benchmark_suite/training_data/runs/alphazero-scale-a-20261211'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/validation_cost.py `
    --run "$run" --output "$run/validation-cost-ablation-replay" `
    --seed 95250001 --seed 95250002 --turns 24 --jobs 4
```

### Why the red–white outliers took so long

The completed outlier used 72.3 times as much CPU as a shorter game
with the same decks and search budget. It played 1.79 times as many
turns, ran 2.32 times as many searches per turn, and spent 17.4 times
as much CPU per search. Trajectories per search stayed at 128.

| Archived red–white game | Turns | Searches | CPU per search | Total CPU | Late battlefield permanents | Late encoded relations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 95250000 | 24 | 90 | 0.31 s | 27.66 s | 20 | 767 |
| Seed 95250006 | 43 | 374 | 5.35 s | 1,999.25 s | 43 | 3,156 |

Board and relation columns are medians over saved roots within five
turns of the end. The outlier had 5,437 encoded relations on one saved
turn-42 root. In its bounded replay, median policy evaluations per
observed search grew from 220 through turn 15 to 851 in turns 25–30.
Median leaf evaluations stayed at 128. White's life total rose from 20
at the start to 37 by turn 30 and reached 100 in archived late roots.
The early replay shows the lifegain board with Impassioned Orator and
Angel of Vitality and a red battlefield with multiple Goblins.

The unfinished seed, 95250002, exhibited a separate source of slow game
progress. On white turns 21, 23, 25 and 27, the agent declined both
Serra Angel and Leonin Warleader attacks. Goblin Trashmaster was the
only untapped opposing creature at those recorded choices. At Serra
Angel's turn-23 root, the standalone policy gave attack 47.8% probability.
Search gave skip 67 visits at mean value −0.0128 and attack 61 visits
at −0.0130. The visit-based final decision favored skipping. Red stayed
at 20 life through turn 30. The replay covers this prefix, and the
original game was stopped after reporting turn 95.

Removing three out of every four relation rows from the archived
outlier positions reduced median CPU time for the dense native forward
benchmark from about 47 ms to 21–23 ms on the same saved inputs. This
ablation changes the model inputs. The dense benchmark includes
training-side batch setup and is separate from cached sparse inference
in the engine. It isolates the cost of the large relation sets.

The bounded replays and archive measurements use the initial model from
the scaled run. Board traces stop after the turn cap or at the first
observed decision after the CPU cap. The exact native search timing
logs for each replay are saved as `extreme-search-*.log` in the run folder.

```powershell
$run = 'Cards/benchmark_suite/training_data/runs/alphazero-scale-a-20261211'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/validation_board_trace.py `
    --run "$run" --seed 95250002 --turns 30 --cpu-seconds 120 `
    --output "$run/extreme-validation/combat-roots-replay.jsonl"
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/validation_relation_cost.py `
    --run "$run" --output "$run/extreme-validation/archived-forward-replay.json"
```

### Matched-world Serra Angel attack comparison

The diagnostic build replays seed 95250002 and intercepts the live
Serra Angel declaration on white turns 23 and 27. It borrows the live
search history and forces skip or attack. Each arm gets the same number
of trajectories in each admitted world. Each mode uses three sampling
seeds and four worlds per seed at each root. The full replay matches all
101 logged decisions and their work counters from the pinned DLL.

| Turn | Evaluator | Trajectories per arm | Skip Q | Attack Q | Attack-favored / skip-favored / tied worlds |
| --- | --- | ---: | ---: | ---: | ---: |
| 23 | Neural, depth 16 | 192 | -0.01266 | -0.01303 | 8 / 4 / 0 |
| 23 | Neural, depth 48 | 384 | -0.01201 | -0.01198 | 9 / 3 / 0 |
| 23 | Uniform terminal rollout | 1,536 | 0.99219 | 0.99935 | 1 / 1 / 10 |
| 27 | Neural, depth 16 | 192 | -0.01305 | -0.01307 | 7 / 5 / 0 |
| 27 | Neural, depth 48 | 384 | -0.01308 | 0.00274 | 10 / 2 / 0 |
| 27 | Uniform terminal rollout | 1,536 | 1.00000 | 1.00000 | 0 / 0 / 12 |

Depth 16 lowered red's life by about four at the attack leaf on both
turns. Its leaves nearly always reached red's next turn. They stopped
before the full turn response had finished. At depth 48, 373 of 384
trajectories per arm on turn 23 and all 384 on turn 27 reached the
next white turn. This mode increases the depth, expansion allowance
and number of trajectories together.

The depth-48 attack on turn 27 found six terminal wins. The remaining
attack leaves averaged about -0.0131, close to the skip average. On turn
23, the terminal mode found 1,535 wins and one cutoff for attack, and
1,530 wins and six losses for skip. On turn 27 it won all 1,536 rollouts
per action. These results refer to the uniform continuation policy.
The two roots are from one game and do not establish an attack policy.

The table treats per-world value differences above `1e-9` as signed, so
the world counts include numerically small differences. The archived
world rows include paired visit counts, loss and draw counts, cutoff
counts and the number of completed responses at the tree leaf. The
terminal rollout uses matched random streams per pair. Its response
counts describe the tree before the playout.

```powershell
$run = 'Cards/benchmark_suite/training_data/runs/alphazero-scale-a-20261211'
$experiment = "$run/extreme-validation"
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/prepare_paired_attack.py `
    --source Cards/artifacts/pa-src
cmake -S Cards/artifacts/pa-src -B Cards/artifacts/pa-build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=OFF
cmake --build Cards/artifacts/pa-build --config Release --target cards_priority --parallel 3
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/validation_board_trace.py `
    --run "$run" --library Cards/artifacts/pa-build/Release/cards_priority.dll `
    --output "$experiment/paired-serra-decisions-replay.jsonl" --seed 95250002 --turns 30 --cpu-seconds 600 `
    2> "$experiment/paired-serra-worlds-replay.log"
& .venv/Scripts/python.exe -B Cards/benchmark_suite/training_data/summarize_paired_attack.py `
    --worlds "$experiment/paired-serra-worlds-replay.log" --replay "$experiment/paired-serra-decisions-replay.jsonl" `
    --reference "$experiment/combat-roots-95250002.jsonl"
```

### Combat transition head

Schema 4 collection can label an eligible attacker declaration with two
outcomes, one for attacking with that creature and one for skipping it.
Both arms start in the same sampled world and use the same initial random
stream for uniform legal continuation. The sampler uses the acting player's
current knowledge. Its label rollouts begin at the live decision. They stop
at postcombat main or a terminal or turn boundary. A world contributes only
when both arms complete within the 128-step limit.

The targets are signed changes for each player in life, hand size,
battlefield creature count and untapped creature count excluding creatures
with a general can't-block ability. The auxiliary loss trains the shared
encoder on both the absolute changes and the difference between the two
actions. The labels carry zero direct policy or value reward. The native
policy/value export uses the shared encoder weights and keeps its existing
file format and forward pass. The training checkpoint stores the head
and its optimizer state for warm starts and diagnostics.

The smoke run used 12 training games and 8 held-out games featuring red.
It labeled 100 training and 70 held-out positions with four matched worlds
each. A collection with identical seeds and budgets produced identical
policy/value dataset arrays with the transition flag disabled. At the
checkpoint selected by held-out policy/value loss, prediction errors were:

| Metric on the 70 held-out pairs | Transition head | Zero-change baseline |
|---|---:|---:|
| Normalized MSE across all eight fields | 0.00985 | 0.01545 |
| Opponent life, attack-minus-skip MAE | 1.10 life | 2.09 life |
| Own ready creatures, attack-minus-skip MAE | 0.45 creatures | 0.95 creatures |

On both archived Serra Angel roots, attacking dealt four damage on average
and left the ready-creature count unchanged. The head predicted
about 1.81 and 1.85 additional damage relative to skipping. It also
predicted roughly 0.7 fewer ready creatures after attacking, contrary to
Serra Angel's vigilance. This run measures prediction quality on a small
sample. Effects on agent strength and game duration remain unmeasured.

Run the smoke experiment from the repository root. Use a fresh output
directory for another run. If the archived validation run is available,
the final command replays its two Serra Angel roots.

```powershell
cmake -S . -B Cards/artifacts/transition-build -G 'Visual Studio 17 2022' -A x64 -DBUILD_TESTING=ON
cmake --build Cards/artifacts/transition-build --config Release --parallel 3 -- /nodeReuse:false
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$runs = 'Cards/benchmark_suite/training_data/runs'
$run = "$runs/combat-transition-smoke-20261211"
$library = 'Cards/artifacts/transition-build/Release/cards_priority.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& $python -B $train collect --library "$library" --output "$run/data" `
    --schema 4 --transition-worlds 4 --open-lists --holdout-deck red `
    --games-per-matchup 2 --validation-games 2 --worlds 4 --iterations 8 `
    --depth 8 --jobs 4 --tactical-per-seat 6 --seed 92000000
& $python -B $train train --library "$library" --data "$run/data" `
    --checkpoint "$run/contrast/checkpoint.npz" --model "$run/contrast/agent.pv" `
    --hidden 16 --epochs 6 --batch-size 32 --transition-weight 0.25
& $python -B Cards/benchmark_suite/training_data/inspect_combat_transition.py `
    --replay "$runs/alphazero-scale-a-20261211" --data "$run/data" `
    --checkpoint "$run/contrast/checkpoint.npz" --library "$library" `
    --output "$run/contrast/serra-replay.json"
```

To collect and train with the head in a new generation run, pass
`--schema 4 --transition-worlds 4 --transition-weight 0.25` to
`Cards/tools/learn_native.py`. These settings are recorded in the run
configuration for reproducible resumes.

### Capped transition training

The pilot warm-starts from the archived initial network with
`--cutoff-value -0.05`. A game is capped at 32 turns or 1,200 decisions
by either player. Both seats receive a value target of −0.05 on kept
positions from a capped game. A rules draw is 0 and a win or loss is ±1.
Capped samples preserve their visits and combat transition targets.
The cap target takes precedence over optional teacher-value blending.
Collection reports cap types separately, and capped positions do not
count toward win/loss classification accuracy.

The shared penalty is applied to self-play training and held-out value
targets. Arena games report cutoffs separately and keep the usual
win/draw/loss scoring on completed pairs. Turn and decision caps are
deterministic. A computationally expensive search can still take time
before the game reaches either cap.

The pilot retained six turn-capped training games out of 72, yielding
192 examples with the cutoff target. All 16 held-out games reached a
rules result. There were no limit retries. The longest game used 21.53
worker CPU seconds with this pilot's search budget.
The fit selected epoch three of four by the joint policy/value validation
loss. On 62 held-out combat pairs, the attack-minus-skip opponent life
error was 1.68 life, with 2.48 life for a zero-change prediction. The
held-out set contained no capped games, so this measures transition
prediction and ordinary outcome fit.

The exported candidate won eight games against its starting network,
lost seven and hit the turn cap once in the 16-game arena. The score was
50% across the seven completed seat-swapped pairs. This comparison checks
the end-to-end checkpoint in play. The training head and cutoff target
were enabled together, and the arena does not measure their separate
effects on stalling.

```powershell
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$runs = 'Cards/benchmark_suite/training_data/runs'
$base = "$runs/alphazero-scale-a-20261211"
$run = "$runs/capped-transition-20261211"
$library = 'Cards/artifacts/transition-build/Release/cards_priority.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& $python -B $train collect --library "$library" --output "$run/data" `
    --teacher puct-final-neural --teacher-model "$base/initial.pv" `
    --schema 4 --opponent-features --open-lists --holdout-deck red `
    --games-per-matchup 12 --validation-games 4 --shard-size 2 --seed 98030000 `
    --iterations 24 --worlds 4 --depth 12 --jobs 4 --root-noise 0.2 `
    --root-concentration 6 --move-temperature 1 --temperature-turns 6 `
    --turn-limit 32 --decision-limit 1200 --cutoff-value -0.05 --transition-worlds 4
& $python -B $train train --library "$library" --data "$run/data" `
    --checkpoint "$run/model/checkpoint.npz" --model "$run/model/agent.pv" `
    --warm-start "$base/initial.npz" --hidden 32 --epochs 4 --batch-size 48 `
    --transition-weight 0.25
& $python -B Cards/tools/evaluate_native_prior.py --library "$library" `
    --model "$run/model/agent.pv" --baseline-model "$base/initial.pv" --output "$run/arena" `
    --neural-value --final-neural-value --open-lists --holdout-deck red `
    --seed 109030000 --pairs-per-matchup 2 --iterations 24 --worlds 4 --depth 12 `
    --turn-limit 32 --decision-limit 1200 --jobs 4
```

For capped generations, pass the same limit and transition options to
`Cards/tools/learn_native.py`. In this mode, the cycle forwards the turn
and decision caps to the promotion arena and keeps the cutoff value in
the collection configuration.

#### 50-turn follow-up

For the follow-up, use `$run = "$runs/capped-transition-50t-20261211"` and
`--turn-limit 50` in both collection and arena. The starting network,
seeds, 1,200-decision cap per seat, −0.05 cutoff target, and remaining
settings are the same as in the 32-turn pilot.

All six games truncated in the first run reached a rules result on turns
33, 33, 33, 35, 35 and 47. Across all 88 games, the 50-turn run retained
zero cutoffs and made zero retries. The 38 shards without prior cutoffs
matched array for array apart from the CPU timing field. Total collection
consumed 285.38 worker CPU seconds, up from 277.30 seconds in the
32-turn pilot.

The four-epoch fit and native export completed. The follow-up candidate
won seven of 16 arena games against its starting checkpoint. All eight
seat-swapped pairs completed. This batch contained no −0.05 targets,
so it cannot measure the effect of learning from that penalty.

#### 1,000-game run with game-level validation

The collector uses all ten distinct deck pairings in both splits.
For each pairing it generates 90 training games and 10 validation games
with disjoint seeds and balanced starting seats. Every position from one
game stays in its own split. The validation plays use the same search
budget and teacher with the usual collection behavior of disabling root
noise and temperature sampling. This measures generalization to new
games with these matchups. A deck holdout can measure transfer to decks
absent from training in a separate experiment.

The run uses the 50-turn pilot's configuration and archived starting
checkpoint. Each game keeps the 1,200-decision cap per seat, a cutoff
target of −0.05 for both players, and four matched worlds per combat
transition label. No capped game is retried.

```powershell
$python = '.venv/Scripts/python.exe'
$train = 'Cards/tools/train_native.py'
$runs = 'Cards/benchmark_suite/training_data/runs'
$base = "$runs/alphazero-scale-a-20261211"
$run = "$runs/capped-transition-50t-1000-20261211"
$library = 'Cards/artifacts/transition-build/Release/cards_priority.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& $python -B $train collect --library "$library" --output "$run/data" `
    --teacher puct-final-neural --teacher-model "$base/initial.pv" `
    --schema 4 --opponent-features --open-lists `
    --games-per-matchup 90 --validation-games 10 --shard-size 5 --seed 128030000 `
    --iterations 24 --worlds 4 --depth 12 --jobs 6 --root-noise 0.2 `
    --root-concentration 6 --move-temperature 1 --temperature-turns 6 `
    --turn-limit 50 --decision-limit 1200 --cutoff-value -0.05 --transition-worlds 4
if ($LASTEXITCODE -ne 0) { throw 'Collection failed.' }
& $python -B $train train --library "$library" --data "$run/data" `
    --checkpoint "$run/model/checkpoint.npz" --model "$run/model/agent.pv" `
    --warm-start "$base/initial.npz" --hidden 32 --epochs 4 --batch-size 48 `
    --transition-weight 0.25
```

Collection produced 25,058 positions from 900 training games and 2,235
positions from 100 validation games. The splits share zero game seeds.
Of the training positions, 3,817 have paired transition labels. The
validation set has 418 such pairs. One training game hit the turn cap.
All validation games reached a rules result. There were no limit retries.

The fit completed four epochs and selected epoch two by the combined
policy/value validation loss. Value MSE moved from 1.183 at initialization
to 1.001, and policy cross-entropy moved from 0.995 to 0.999. The selected
head's held-out attack-minus-skip opponent life error was 1.53 life.
Predicting zero difference gave 2.43 life error on the same positions.
The portable model passed the fit command's native/Python prediction
parity check. This run measures held-out prediction on the same deck
pairings.

#### Validation replay at the earlier search budget

The replay uses the same 100 validation seeds, starting seats, deck
pairings, frozen teacher, encoder, and game caps from the 1,000-game
run. It uses 128 trajectories and depth 16 with four sampled worlds.
The earlier result used 24 trajectories and depth 12. This is a
comparison of the two search budgets together. A single game per
shard keeps results resumable and lets completed games be inspected
while slower games continue.

```powershell
$runs = 'Cards/benchmark_suite/training_data/runs'
$base = "$runs/alphazero-scale-a-20261211"
$run = "$runs/capped-transition-50t-1000-20261211/validation-128"
$library = 'Cards/artifacts/transition-build/Release/cards_priority.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

& .venv/Scripts/python.exe -B Cards/tools/train_native.py collect `
    --library "$library" --output "$run/data" `
    --teacher puct-final-neural --teacher-model "$base/initial.pv" `
    --schema 4 --opponent-features --open-lists `
    --games-per-matchup 0 --validation-games 10 --shard-size 1 --seed 128030000 `
    --iterations 128 --worlds 4 --depth 16 --jobs 6 `
    --turn-limit 50 --decision-limit 1200 --cutoff-value -0.05 --transition-worlds 4
```

All 100 validation seeds matched the archived lower-budget run. The
paired results are saved in `validation-128/comparison.json`. Games
that reached a cap are included in the CPU statistics.

| Metric | 24 trajectories, depth 12 | 128 trajectories, depth 16 |
|---|---:|---:|
| Total worker CPU | 265.22 s | 4,480.61 s |
| Median game CPU | 1.46 s | 15.33 s |
| 90th percentile game CPU | 5.28 s | 80.23 s |
| Slowest game CPU | 35.91 s | 1,039.34 s |
| Games above 60 CPU seconds | 0 | 13 |
| Games stopped at the turn cap | 0 | 1 |

Total worker CPU increased by 16.9×. The median of the per-seed CPU
ratios was 8.68×. For the slowest game, white/red seed 133030006,
the lower-budget run used 6.86 CPU seconds and 102 searches, ending
on turn 20. The higher-budget run used 1,039.34 CPU seconds and 474
searches, ending naturally on turn 45. The turn cap still allows
substantial work on a game that finishes before turn 50.

#### Stopped overnight pilot and current training commands

The overnight runner exited during its smoke fit before starting either
large collection. Its completed smoke shards remain archived. Use the
[current training commands](TRAINING_COMMANDS.md) for the new request
budgets, bounded teacher, and timing logs. The
[request audit](MCTS_REQUEST_AUDIT.md) identifies the ranked UCT paths
reused by the new teacher.
