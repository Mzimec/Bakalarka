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
