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

### Nativní turnaj variant UCT

Čisté UCT lze porovnat bez načtení modelu. Používají se nativní
partie s úplnými deklaracemi boje, historii udržuje nativní engine.

```powershell
$run = 'Cards/benchmark_suite/leaf_value/runs/my-uct-variants-anb-3000'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/leaf_value/bench.py matches --output $run --baseline uct-uniform --variants uct-c04 uct-robust uct-c04-robust --iterations 316 --worlds 8 --depth 16 --seed 51200003 --seeds 50 --jobs 10
```

Pět startovních ANB balíků dává deset různých dvojic barev. Každá
varianta hraje proti `uct-uniform` 50 seedů na každou dvojici balíků
a na každý seed dvě partie s vyměněnými agenty. Tím si vymění balík
a kdo začne. Celkem jde o 500 párů a 1 000 partií na variantu.
Herní limity se evidují odděleně od remíz a interval se počítá z
párů s oběma dohranými partiemi.

Výsledky níže jsou z `runs/uct-variants-anb-3000/`. Sloupec
skóre počítá půl bodu za remízu a zahrnuje jen páry se dvěma
dohranými partiemi. 95% bootstrap převzorkovává celé spárované seedy
samostatně pro každou kombinaci balíků. Čas zahrnuje hledání
ve skutečných pozicích dosažených při deseti souběžných zápasech.

| Varianta proti výchozímu UCT | Výhry–prohry–remízy | Limity | Párové skóre | 95% interval | ms na search varianta / výchozí |
|---|---:|---:|---:|---:|---:|
| C = 0,4 | 478–516–0 | 6 | 48,0 % | 45,4 % až 50,7 % | 58,13 / 57,79 |
| Robust-max | 509–486–0 | 5 | 51,1 % | 48,5 % až 53,6 % | 59,00 / 58,82 |
| C = 0,4 + robust-max | 499–499–0 | 2 | 49,9 % | 47,3 % až 52,7 % | 58,99 / 58,81 |

Dokončené páry z 500 na variantu: C = 0,4 494, Robust-max 495, C = 0,4 + robust-max 498.
Běh trval 34,66 min a provedl 347 873 hledání.


V jednotlivých dvojicích balíků následují výhry–prohry–remízy
z pohledu varianty. Každá buňka odpovídá 100 naplánovaným partiím.
Rozdíl do 100 tvoří partie ukončené herním limitem.

| Dvojice balíků | C = 0,4 | Robust-max | C = 0,4 + robust-max |
|---|---:|---:|---:|
| white/blue | 51–49–0 | 48–52–0 | 52–48–0 |
| white/black | 40–59–0 | 51–46–0 | 51–48–0 |
| white/red | 49–48–0 | 52–47–0 | 56–44–0 |
| white/green | 51–48–0 | 52–48–0 | 48–51–0 |
| blue/black | 45–55–0 | 48–51–0 | 43–57–0 |
| blue/red | 54–46–0 | 52–48–0 | 54–46–0 |
| blue/green | 49–51–0 | 56–44–0 | 43–57–0 |
| black/red | 44–56–0 | 53–47–0 | 53–47–0 |
| black/green | 52–48–0 | 53–47–0 | 52–48–0 |
| red/green | 43–56–0 | 44–56–0 | 47–53–0 |

### Znovupoužití stromu a přesné koncové stavy

`uct-reuse` pro každého hráče uchovává až 512 doporučených akcí z
předchozího searchu. Při shodě pozorované cesty a viditelných faktů
může jednu aktuálně legální akci přesunout na začátek menu. Nový strom
počítá návštěvy i hodnoty od začátku. Protože klíče složených plánů
platí jen uvnitř jednoho stromu, takové plány se nepřenášejí.

`uct-terminal` ukládá výsledek přímého terminálního kořenového přechodu
v rámci jednoho vzorkovaného světa. Při opakování přeskočí stejný
přechod a stále zaúčtuje trajektorii i odměnu. Předčasné ukončení celého
searchu je omezené na přímou deterministickou výhru, když jsou obě
knihovny prázdné a celá soupeřova ruka je veřejně známá.

```powershell
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$runs = 'Cards/benchmark_suite/leaf_value/runs'
$common = @('--baseline', 'uct-uniform', '--variants', 'uct-reuse', 'uct-terminal', '--worlds', '8', '--depth', '16', '--jobs', '8')
& .venv/Scripts/python.exe -B $bench matches @common --output "$runs/my-uct-reuse-terminal-fixed" --iterations 316 --seed 51510003 --seeds 5
& .venv/Scripts/python.exe -B $bench matches @common --output "$runs/my-uct-reuse-terminal-timed" --iterations 4096 --clock-ms 16 --seed 51610003 --seeds 3
```

Nativní aréna použila všech deset dvojic ANB balíků a oba starty.
Ve 40 kontrolních partiích v `uct-reuse-terminal-smoke` vyšlo pořadí
akcí 14–6 a terminální režim 10–10. Hlavní série používají nové seedy.
Časovaný běh vyhradí pro úvodní hledání 32 trajektorií na obou stranách.
Časy v tabulce zahrnují souběh osmi zápasů.

| Rozpočet | Varianta | Výhry–prohry–remízy | Limity | Párový 95% interval | ms na search varianta / výchozí |
|---|---|---:|---:|---:|---:|
| 316 trajektorií | Pořadí akcí z minulého stromu | 55–44–0 | 1 | 50,0 % až 62,2 % | 62,98 / 63,74 |
| 316 trajektorií | Terminální režim | 50–50–0 | 0 | 50,0 % až 50,0 % | 65,31 / 65,04 |
| 16 ms | Pořadí akcí z minulého stromu | 30–30–0 | 0 | 41,7 % až 58,3 % | 16,13 / 16,14 |
| 16 ms | Terminální režim | 30–30–0 | 0 | 40,0 % až 60,0 % | 16,14 / 16,12 |

Interval vychází z celých dvojic partií, vzorkovaných po kombinacích
balíků. Při 316 trajektoriích se shodný uzel našel u 1 713 z 5 675
hledání. Pořadí se změnilo u 1 068 z nich. Při 16 ms se pořadí změnilo
u 1 100 z 4 724 hledání.

Terminální režim při 316 trajektoriích zachoval vítěznou stranu, délku
i počty trajektorií ve všech 50 dvojicích zápasů. Ušetřil 228 z
438 961 218 simulátorových posunů. V hlavních sériích se podmínka pro
prokázanou výhru před searchem nevyskytla. Pokrývá ji nativní test
s vyhodnocením smrtícího Shocku a s variantou se skrytou kartou
v knihovně.

#### Rozšířená série na nových seedech

Série přidává 1 000 partií se stejnou nativní knihovnou, všemi deseti
dvojicemi ANB balíků a osmi souběžnými zápasy. Každá varianta má
100 párů při 316 trajektoriích a 150 párů při limitu 16 ms. Z obou
sériích se používají jiné seedy než v pilotu.

```powershell
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$runs = 'Cards/benchmark_suite/leaf_value/runs'
$common = @('--baseline', 'uct-uniform', '--variants', 'uct-reuse', 'uct-terminal', '--worlds', '8', '--depth', '16', '--jobs', '8')
& .venv/Scripts/python.exe -B $bench matches @common --output "$runs/my-uct-reuse-terminal-600-timed" --iterations 4096 --clock-ms 16 --seed 51800003 --seeds 15
& .venv/Scripts/python.exe -B $bench matches @common --output "$runs/my-uct-reuse-terminal-400-fixed" --iterations 316 --seed 52000003 --seeds 10
```

Naměřené série jsou `uct-reuse-terminal-anb-400-fixed` a
`uct-reuse-terminal-anb-600-timed` v adresáři `runs`. Interval počítá
dvojice seedů, v nichž se dohrály obě partie, s půlbodem za remízu.

| Rozpočet | Varianta | Výhry–prohry–remízy | Limity | Párový 95% interval | ms na search varianta / výchozí |
|---|---|---:|---:|---:|---:|---:|
| 316 trajektorií | Přenesené pořadí akcí | 99–100–0 | 1 | 44,9 % až 54,5 % | 64,73 / 63,63 |
| 316 trajektorií | Terminální režim | 99–99–0 | 2 | 50,0 % až 50,0 % | 60,41 / 60,61 |
| 16 ms | Přenesené pořadí akcí | 145–154–0 | 1 | 43,6 % až 53,0 % | 16,10 / 16,09 |
| 16 ms | Terminální režim | 151–147–1 | 1 | 45,8 % až 55,0 % | 16,09 / 16,09 |

Přenesené pořadí se použilo u 2 130 z 11 264 hledání při 316 trajektoriích a u 4 318 z 20 801 hledání při 16 ms.
Terminální cache při stejném počtu trajektorií zachovala vítěznou stranu, délku i počty trajektorií ve všech 100 párech a ušetřila 1 002 z 920 244 201 simulátorových posunů.
Podmínka pro přímou prokázanou výhru před searchem se v těchto partiích nevyskytla.

Časy a trajektorie za 16 ms se měřily ve skutečných pozicích dosažených jednotlivými variantami.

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

### Podmíněný přenos kořenových statistik

Experimentální `uct-reuse-stats` používá stávající doporučení pro pořadí
akcí a může navíc převzít kořenové návštěvy a součty hodnot z uzlu
předchozího hledání. Vyžaduje stejnou pozorovanou cestu, pohled hráče,
nastavení horizontu a historie i stejný multiset plochých stavů
vzorkovaných světů. Otisk světa vynechává interní seed a kurzor zdroje
náhody, aby nový search mohl použít vlastní proud náhodných čísel.
Ukládá se pouze uzel, který ve starém hledání navštívily všechny vzorky
a každý v něm měl jediný konzistentní stav.

Po události, která může změnit znalost skrytých karet, se statistiky
zahodí. Doporučená akce může dál ovlivnit pořadí, pokud její klíč odpovídá
nové pozici a je legální. Import má strop 16 návštěv a zhruba osminu
konfigurovaného počtu trajektorií. Počty návštěv se oříznou poměrně podle
jednotlivých hran a jejich průměry se zachovají. Nový search stále dokončí
plný počet nových trajektorií. Předchozí uzel mohl mít kratší zbývající
horizont, proto mají přenesené hodnoty omezenou váhu.

```powershell
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$runs = 'Cards/benchmark_suite/leaf_value/runs'
cmake --build --preset msvc-release --target cards_priority
& .venv/Scripts/python.exe -B $bench matches --baseline uct-uniform --variants uct-reuse uct-reuse-stats --worlds 8 --depth 16 --iterations 128 --seed 52240003 --seeds 4 --jobs 4 --output "$runs/my-uct-reuse-stats"
```

Běh `runs/uct-reuse-stats-anb-160-fixed` srovnal obě varianty s čistým
UCT na stejných 80 zápasech pro každou variantu. Každá z deseti dvojic ANB
měla čtyři seedy a dvě přiřazení agentů k hráčům.

| Varianta proti čistému UCT | Výhry–prohry | Hledání varianty | Změny pořadí | Hledání s přenosem statistik | Průměr ms na hledání |
|---|---:|---:|---:|---:|---:|
| `uct-reuse` | 33–47 | 5 228 | 1 054 | 0 | 19,39 |
| `uct-reuse-stats` | 33–47 | 5 228 | 1 054 | 0 | 19,49 |

V každé odpovídající dvojici zápasů se shodl výsledek, počet tahů
i počty hledání, trajektorií a simulátorových posunů na obou stranách.
Pořadí mělo v každé sérii 1 696 nalezených doporučení. Zkušební režim
v součtu uložil 9 860 kandidátních uzlů. V 687 hledáních nalezl uzel
odpovídající pozorované cestě, ale odmítl jeho statistiky kvůli jiné sadě
světů. Výsledek proto měří přenos pořadí a četnost příležitostí k bezpečnému
importu. Vliv importovaných návštěv na sílu při běžné hře zůstává otevřený.
Časy zahrnují čtyři souběžné zápasy.

Nativní kontrola ověřuje nenulový omezený import v připravené pozici,
odmítnutí po změně počtu vzorků, vyčištění statistik po zahrání karty
z ruky, zachování rozpočtu a obnovu živé pozice. Prošly čtyři sady CTest.

Navazující [experimenty s čistým UCT](PURE_UCT.md) srovnávají varianty při shodném rozpočtu simulovaných voleb.

[Heuristické řazení velkých bojových deklarací](COMBAT_ORDERING.md) ověřuje volitelný režim UCT na kontrolních pozicích a v aréně.

## Široké a vícekrokové requesty

`uct-ranked-requests` je volitelný nativní režim se stejnými 64
deklaracemi útoku a bloku a se stejným uniformním rolloutem jako
`uct-combat-ranked`. U širokých menu cílů kombinuje přednostní návrhy,
náhodné kandidáty a průchod napříč skupinami prvních cílů. Malá menu
zůstávají úplná. Na nativní cestě, která umí provést celý plán, skládá
víceslotový targeting, přidělení poškození jednoho útočníka, vícenásobné
zahození či obětování a pořadí současných triggerů stejného hráče.
Pravidlový engine nadále rozhoduje o přerušení kvůli nové volbě,
reakci nebo replacement efektu.

Pro vybrané akce s generickou cenou přidává na kořeni až čtyři
alternativní platby celkem. Jedna alternativa obsahuje tapnutí konkrétní
země a hned poté platbu stejné akce. Rozlišuje dostupné barvy a stav
manových bytostí po zaplacení. Slučování triggerů se opírá o stávající
ekvivalenci řádků. Generátor pro složenou volbu omezuje počet návrhů.
U atomických dvojic cílů engine stále nejdřív vypíše legální dvojice
a poté se omezuje stromové menu.

Z kořene repozitáře.

```powershell
cmake --build --preset msvc-release --target cards_native cards_tactical_benchmark
$native = 'Cards/artifacts/cpp-priority-build/Release/cards_tactical_benchmark.exe'
& $native --request-study 32 2 16 32
& Cards/artifacts/cpp-priority-build/Release/cards_native.exe --search uct-ranked-requests --selection uct --worlds 8 --iterations 128 --depth 16 --random-candidates 32
$root = 'Cards/benchmark_suite/leaf_value'
& .venv/Scripts/python.exe -B "$root/bench.py" matches --baseline uct-combat-ranked --variants uct-ranked-requests --worlds 8 --depth 16 --iterations 4096 --choice-budget 6000 --seed 57220003 --seeds 11 --jobs 6 --sprt --output "$root/runs/uct-ranked-requests-6000-220"
```

Volba `--random-candidates` přijímá 0 až 62, výchozí hodnota je 14.
Určuje počet míst pro náhodně vybrané kandidáty v širokém menu
`uct-ranked-requests`, včetně deklarací útoku a bloku. Dvě místa jsou
vyhrazená pro přednostní návrhy. Při hodnotě 32 zbývá 30 míst pro
heuristicky seřazené kandidáty. Malé nabídky, které lze projít celé,
zůstávají úplné. Poslední argument `--request-study` přidá srovnání
zvolené hodnoty s výchozí hodnotou 14 na stejných pozicích a seedech.
Pro přímé srovnání v celé partii použij výchozí a konfigurovanou
variantu téhož search při stejném rozpočtu.

```powershell
& .venv/Scripts/python.exe -B Cards/benchmark_suite/leaf_value/bench.py matches --baseline uct-ranked-requests --variants uct-ranked-requests-custom --random-candidates 32 --choice-budget 6000 --worlds 8 --depth 16 --iterations 4096 --seeds 11 --jobs 6 --output Cards/benchmark_suite/leaf_value/runs/uct-ranked-requests-random32
```

V kontrolní pozici s 197 akcemi kleslo menu na 64. Při 32 trajektoriích
a dvou světech se průměrný počet navštívených prvních cílů zvýšil z 3 na
14 a medián klesl z 0,96 na 0,87 ms. Správnou dvojici navštívily obě
varianty ve všech 32 seedech. Vybraly ji v 0 a 1 případu. Při 128
trajektoriích vyšly zásahy 0 a 2. Kontrolní pozice s 17 akcemi měla v obou
režimech shodný počet zásahů v každém měřeném rozpočtu.

V aréně při cíli 6 000 simulovaných voleb na hledání měla nová varianta
104 výher, 115 proher a jednu remízu. Párové skóre 47,5 % mělo 95%
bootstrapový interval 43,2–51,6 %. Průměrná doba hledání při souběhu
šesti partií byla 5,04 ms pro novou variantu a 4,83 ms pro kontrolu.
Výsledek dokládá lepší pokrytí v širokém targetingu, celkové zlepšení
síly zůstává otevřené.

## Alternativní plány placení many

`uct-mana-requests` předkládá UCT celé akce s odlišnou platbou.
Běžná automatická platba je jeden z kandidátů. Další kandidáti
obsahují legální posloupnost tapnutí zemí nebo aktivací manových
schopností a původní kouzlo či aktivaci. Před vložením do nabídky
generátor ověří každý krok a obnoví stav. Při provedení plánu engine
zaplatí cenu z připravené many. Plán je součást rozhodnutí o akci
a mezi jeho kroky se nepředává priorita.

Při široké nabídce platí společný limit 64 akcí a volba
`--random-candidates`. Generátor zkouší nejvýše osm různých cenových
requestů v jedné nabídce a omezený počet kombinací zdrojů. Varianty
se stejnou zbylou manou, počty dostupných zemí po barvách a stejnými
tapnutými manovými bytostmi mají jednoho zástupce. Již připravený
mana pool a případy vyžadující replacement volbu obslouží běžný
platič. Benchmark povoluje legální manuální mana akce oběma agentům.

Z kořene repozitáře.

```powershell
cmake --build --preset msvc-release --target cards_native
& Cards/artifacts/cpp-priority-build/Release/cards_native.exe --search uct-mana-requests --selection uct --random-candidates 32
& .venv/Scripts/python.exe -B Cards/benchmark_suite/leaf_value/bench.py matches --baseline uct-ranked-requests --variants uct-mana-requests --choice-budget 6000 --worlds 8 --depth 16 --iterations 4096 --seeds 11 --jobs 6 --output Cards/benchmark_suite/leaf_value/runs/uct-mana-requests-6000
```

V kontrolní pozici s `Counterspell` vznikl vedle automatické platby
dvěma ostrovy druhý plán, který použil ostrov a `Ilysian Caryatid`
a ponechal druhý ostrov volný. Kontrola ověřila proveditelnost
a obnovu stavu. V pilotu deseti párů při 6 000 simulovaných volbách
na hledání měl nový režim 11 výher a 9 proher. Průměrná doba hledání
při souběhu dvou partií byla 5,19 ms oproti 4,96 ms. Pilot ověřuje
průchod partií, na závěr o síle je potřeba více nezávislých seedů.

Pro učitele tréninku sítě přidává sada režim `uct-uniform-mana`
(`--teacher uct-uniform-mana` v `Cards/tools/train_native.py`).
Ve stromu předkládá MCTS alternativní platební plány stejně jako
`uct-mana-requests` (bez heuristického skórování zdrojů; ořez na 64
položek vždy zachová po jednom zástupci od každé základní akce).
V rolloutu používá pro zrychlení zkratku přes běžný automatický
platič (`pay_mana`) bez rozvětvování platebních kombinací. Na kořeni
slučuje návštěvy a hodnoty všech platebních variant téže akce do
jednoho řádku statistik a učiteli předá cílovou akci (`plan.back()`),
takže slovník akcí modelu zůstává nezměněný. Zápasový runner také
přeskakuje hledání na prioritě bez jiných voleb než `Pass` (i když
je povolený `MenuFlag::offer_mana`), čímž snižuje počet hledání u
`uct-uniform-mana` i `uct-mana-requests` na úroveň výchozího UCT.

```powershell
& .venv/Scripts/python.exe -B Cards/benchmark_suite/leaf_value/bench.py matches --baseline uct-uniform --variants uct-uniform-mana --worlds 8 --depth 16 --iterations 4096 --choice-budget 6000 --seed 57250003 --seeds 11 --jobs 6 --sprt --output Cards/benchmark_suite/leaf_value/runs/uct-uniform-mana-6000-220
& .venv/Scripts/python.exe -B Cards/tools/train_native.py collect --teacher uct-uniform-mana --games-per-matchup 50 --validation-games 10 --iterations 128 --worlds 4 --depth 8 --jobs 6 --output Cards/artifacts/runs/uct-uniform-mana-data
```

V plné aréně 220 partií při cíli 6 000 simulovaných voleb na hledání
dosáhl `uct-uniform-mana` proti výchozímu `uct-uniform` výsledku
**105–114** (1 limit tahů, 109 dokončených párů, párové skóre **47,7 %**,
95% bootstrapový interval **44,5–50,9 %**). Počet hledání byl
srovnatelný (17 684 oproti 18 194) a průměrný čas při souběhu šesti
partií byl 9,39 ms oproti 8,60 ms. Sběr i jednoepochový trénink na
20 kouřových partiích v `train_native.py` prošly bez chyb.
