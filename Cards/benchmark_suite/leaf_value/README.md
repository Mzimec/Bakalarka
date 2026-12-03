# Hodnota listu v nativním IS-MCTS

[Ablace simulací až do konce partie](ROLLOUTS.md) má vlastní výsledky a příkazy.
[T1 s UCT a náhodným dohráním](T1.md) porovnává učitele ve stejné časované aréně.

Benchmark drží stejný Deep Sets v2 prior, PUCT výběr, vzorkování a rozpočet.
Mění způsob, jakým search vyhodnocuje otevřený list. Všechny režimy používají
výsledek dohraného listu přímo.

| Režim | Hodnota otevřeného listu |
| --- | --- |
| `material` | `material_value` v aktuální pozici |
| `neural` | Naučená hodnota. Při nepodporované pozici se použije `material_value`. |
| `playout` | Až osm legálních posunů podle nejvyššího `prior_score` aktuálního hráče, pak `material_value`. |
| `mixed` | Průměr hodnoty `neural` a `playout` v poměru 50 : 50. |

Playout používá stejný vzorkovaný svět a jeho stav po vyhodnocení obnoví
undo logem. Jeho kroky jsou součástí `advances` i času searchu. Rozpočet
vyrovnává počet trajektorií, jejich cena se mezi režimy liší.

## Spuštění z kořene repozitáře

Potřebuješ nativní C++ Release build, Python s NumPy, Python referenci
a existující model Deep Sets v2. Pokud je Python reference jinde, nastav
`CARDS_PYTHON_REFERENCE` na její složku `Cards`. Současný trénovaný
checkpoint, export a kopie učitelské knihovny jsou v adresáři `$training`.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release --target cards_tactical_benchmark
$python = '.venv/Scripts/python.exe'
$native = 'Cards/artifacts/cpp-priority-build/Release/cards_tactical_benchmark.exe'
$training = 'Cards/artifacts/native-training-anb-500'
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$run = 'Cards/benchmark_suite/leaf_value/runs/my-run'
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Force $run | Out-Null
```

### Taktické pozice a cena searchů

```powershell
& $native --leaf-value-study "$training/policy.pv" --iterations 128 --worlds 4 --depth 16 --reference-iterations 12800 |
    Set-Content -Encoding ascii "$run/tactics.csv"
if ($LASTEXITCODE -ne 0) { throw 'Taktický benchmark selhal.' }
& $python -B $bench tactics --output $run
```

38 pravidlově ověřených pozic, osm stejných seedů na režim, čtyři světy,
hloubka 16 a až osm kroků pro ustálení stavu. Referenční search má
stejný prior a materiálové listy s rozpočtem 12 800 trajektorií.
`hit` značí shodu s očekávaným tahem scénáře. `reference_agreement`
měří shodu s větším searchem, který se sám může mílit. Pořadí čtyř
testovaných režimů se mezi seedy střídá. `ms` měří search v jednovláknovém
běhu bez vytvoření výchozí pozice a bez zápisu výsledku.

### Párované partie

```powershell
& $python -B $bench matches --model "$training/policy.pv" --output $run --iterations 128 --worlds 4 --depth 16 --seeds 20 --jobs 8
```

Každý režim hraje proti `material` s naučeným priorem. Každý seed a každou
z deseti dvojic ANB balíků hrajeme dvakrát s prohozenými agenty. Tím si
vymění balík i to, kdo začne. Stejné kombinace seedů se použijí pro všechny
tři varianty. `--seeds 4 --jobs 4` spustí kratší běh 240 partií.
`--variants neural playout` vybere jen dva režimy. `matches.jsonl` uchovává
každou partii a `matches-summary.json` výsledky, čas a 95% bootstrap
interval skóre přes celé dvojice, se stratifikací po matchupech.

### Kalibrace value

```powershell
& $python -B $bench calibration --data "$training/dataset" --teacher "$training/native-teacher.dll" --checkpoint "$training/checkpoint.npz" --output "$run/calibration-validation"
& $python -B $bench collect-calibration --data "$training/dataset" --teacher "$training/native-teacher.dll" --games 20 --output "$run/calibration-data"
& $python -B $bench calibration --data "$run/calibration-data" --teacher "$training/native-teacher.dll" --checkpoint "$training/checkpoint.npz" --output "$run/calibration-fresh"
```

Původních 500 validačních her sloužilo i k výběru epochy. Druhý příkaz
vytvoří 200 nových her stejného heuristického učitele s odlišnými seedy.
`calibration-positions.csv` obsahuje predikci, výsledek, fázi a tah.
`calibration-summary.json` počítá Brierovo skóre pro očekávaný výsledek
po převodu hodnoty z `[-1, 1]` na `[0, 1]`. Remíza má váhu 0,5.
Pro kalibraci rozděluje predikce do deseti intervalů a v každém porovnává
průměrnou predikci se skutečným skóre. Nižší Brier i kalibrační chyba jsou
lepší. Jde o pozice z našeho self-play. Kalibrace proti externím soupeřům
by vyžadovala jejich pozice s predikcemi před provedením tahu.

Každý opakovaný běh ulož do nového adresáře pod `runs/`. Surové výsledky
jsou lokální a Git je ignoruje.

## Naměřené výsledky

### Taktické pozice

| Hodnota listu | Shoda s očekáváním | Shoda s referencí | Medián searchu |
| --- | ---: | ---: | ---: |
| `material` | 234 / 304 | 280 / 304 | 2,56 ms |
| `neural` | 177 / 304 | 223 / 304 | 4,25 ms |
| `playout` | 242 / 304 | 288 / 304 | 2,74 ms |
| `mixed` | 224 / 304 | 270 / 304 | 4,40 ms |
| Reference 12 800 trajektorií | 258 / 304 | — | 249,59 ms |

Celý přírůstek krátkého playoutu se soustředil do jedné z 38 pozic.
V `next-turn/keep-murder-open-for-haste` trefil správný tah ve všech osmi
seedech. Materiál a samotná síť ho netrefily v žádném. Síť mimo jiné
prohrála všech osm porovnání v `combat/attack-with-trick`, kde materiál
i playout zvolily očekávaný útok ve všech seedech.

Surová data jsou v `runs/local-128/tactics.csv` a `tactics-summary.json`.

#### Proč playout pomohl v pozici s Murderem

Stejná taktická pozice v osmi seedech vyprodukovala shodnou stopu. Obě
knihovny v této pozici obsahují jen hory a `Volcanic Dragon` je v soupeřově
ruce odhalený. Čísla níže jsou pro jeden seed.

```powershell
$traceDir = Join-Path $run 'murder-trace'
New-Item -ItemType Directory -Force $traceDir | Out-Null
$exe = (Resolve-Path $native).Path
foreach ($seed in 7,13,31,47,101,260,1201,2026) {
    $job = Start-Process -FilePath $exe -Wait -PassThru -WindowStyle Hidden `
        -ArgumentList @('--murder-trace', "$training/policy.pv", '--seed', "$seed", '--iterations', '128', '--worlds', '4', '--depth', '16') `
        -RedirectStandardOutput "$traceDir/trace-$seed.csv" -RedirectStandardError "$traceDir/root-$seed.txt"
    if ($job.ExitCode -ne 0) { throw "Stopa pro seed $seed selhala." }
}
```

| Tah na kořeni | Návštěvy materiál / playout | Průměr materiál / playout | Změna po playoutu na stejných trajektoriích |
| --- | ---: | ---: | ---: |
| Pass | 6 / 86 | −0,460 / −0,401 | +0,011 |
| Sanitarium Skeleton | 122 / 42 | −0,475 / −0,751 | −0,289 |

První dvě číselné dvojice porovnávají samostatné searche. Poslední sloupec
používá výhradně navštívené trajektorie playoutu. Na každé odečte od
zapsané hodnoty materiál před pokračováním. Je-li k dispozici i dřívější
ustálený bod, používá se pro oba odhady stejná váha 75 % konečný list a
25 % dřívější bod. Tento přepočet měří změnu hodnocení na dané trajektorii.

- Po `pass` je Murder seslaný přímo v playoutu sedmkrát, ve stromu 76krát.
  Na trajektorii 12 Volcanic Dragon prošel ve stromu. Třetí krok playoutu
  na něj seslal Murder. Po vyřešení se materiál zlepšil z −0,609 na −0,425.
- Po seslání Skeletona dohraje 35 z 83 vyhodnocení playoutu smrtící útok
  draka. Na trajektorii 6 nechá playout soupeře zaútočit a osmý krok
  vyřeší poškození. Materiál listu byl −0,532 a playout dostal −1. Při
  započtení dřívějšího bodu se do stromu vrátilo −0,821.
- Bez pokračování měl `pass` mírně lepší průměr už po šesti návštěvách.
  Materiálový search přesto zvolil více navštěvovaného Skeletona. Playout
  zvětšil rozdíl mezi hodnotami a obrátil i pořadí podle návštěv.
- V 90 z 254 vyhodnocení skončil osmý krok s neprázdným zásobníkem.
  Samotný strom už používá `settled_for_search`. Pro pokračování se nabízí
  stejná podmínka po osmém kroku s pevným stropem, například 16 kroků.

Výpisy jsou v `runs/murder-trace/`. Řádky `tree` a `playout_step` ukazují
stav před akcí. `early_start` a `leaf_start` nesou materiál na začátku
hodnocení, `playout_end` skóre při cutoffu a `backup` hodnotu vrácenou do
stromu. Přepínač porovná zvolenou akci, hodnotu a počty práce s během bez
stopy.

### Párované partie

| Hodnota listu | Výhry a prohry proti `material` | Skóre a 95% interval | Průměrný search v partii, varianta / základ |
| --- | ---: | ---: | ---: |
| `neural` | 211 : 189 | 52,75 % (50,00–55,75 %) | 25,50 / 16,37 ms |
| `playout` | 218 : 182 | 54,50 % (52,00–57,00 %) | 18,46 / 16,72 ms |
| `mixed` | 219 : 181 | 54,75 % (52,25–57,50 %) | 26,95 / 16,27 ms |

Celkem 1 200 partií, bez remíz a ukončení limitem. Playout i směs v tomto
měření překonaly materiál. Směs přidala proti společnému základu jedinou
výhru oproti playoutu a přidala přibližně 46 % času na search. Časy celých
her zahrnují souběh osmi pracovníků. V čistě neuronovém režimu padlo asi
19 % pokusů o hodnocení listu zpět na materiálovou heuristiku.

Surová data a souhrn hlavního běhu jsou v `runs/local-128-20seeds/`.
Pilot se čtyřmi seedy na dvojici je v `runs/local-128/`. Pilotní seedy
jsou podmnožinou hlavního běhu.

### Kalibrace value

| Data | Her / pozic | Brier | Brier odhadu 0,5 | Kalibrační chyba |
| --- | ---: | ---: | ---: | ---: |
| Validace checkpointu | 500 / 3 000 | 0,1488 | 0,2500 | 0,0231 |
| Čerstvé self-play učitele | 200 / 1 200 | 0,1450 | 0,2488 | 0,0248 |

V čerstvých hrách je Brier 0,1243 v boji (424 pozic) a 0,1574 v první hlavní
fázi (622 pozic). Druhá hlavní fáze má 15 pozic a konec tahu 18. Jejich
odhady se proto mohou výrazně změnit s dalšími hrami. Kalibrace hodnotí
výsledek celé partie. Taktická sada poměřuje volbu konkrétní akce.

Kalibrační křivka pro všech 1 200 čerstvých pozic. První čára ukazuje
kalibraci při ideální shodě, druhá pozorované průměrné skóre v každém
intervalu. Hodnoty jsou v procentech.

```mermaid
xychart-beta
    x-axis "Průměrná predikce" [3.8, 14.8, 25.4, 35.1, 45.1, 54.7, 64.6, 75.2, 85.4, 96.8]
    y-axis "Průměrné skóre" 0 --> 100
    line [3.8, 14.8, 25.4, 35.1, 45.1, 54.7, 64.6, 75.2, 85.4, 96.8]
    line [4.9, 17.2, 19.3, 33.8, 46.6, 58.1, 69.4, 70.1, 87.3, 97.2]
```

Validační výsledky jsou v `runs/local-128/calibration-validation/` a čerstvá
kalibrace v `runs/local-128/calibration-fresh/`. Souhrny obsahují také
body pro vykreslení kalibrační křivky po fázích.
