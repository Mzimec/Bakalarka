# Simulace partie z listu IS-MCTS

Všech osm režimů používá stejný naučený prior a stejné vzorkované světy.
Hodnota se počítá pouze v konečném listu stromu. Starší experiment
`leaf-value-study` přimíchával i hodnotu dřívějšího ustáleného stavu.

| Režim | Pokračování | Hodnota při stropu |
| --- | --- | --- |
| `final-material` | 0 kroků | Materiál listu |
| `greedy-8` | Nejvýš 8 kroků podle `prior_score` | Materiál |
| `greedy-32` | Nejvýš 32 kroků podle `prior_score` | Materiál |
| `terminal-greedy` | Jedna simulace s greedy volbou | 0 |
| `terminal-softmax` | Jedna simulace s výběrem podle softmaxu | 0 |
| `terminal-softmax-2` | Průměr dvou simulací s výběrem podle softmaxu | 0 |
| `softmax-8-2` | Průměr dvou softmax pokračování po nejvýš 8 krocích | Materiál |
| `softmax-32-2` | Průměr dvou softmax pokračování po nejvýš 32 krocích | Materiál |

V dohrané simulaci má výhra hodnotu +1, prohra −1 a remíza 0 z pohledu
hráče v kořeni. Dlouhá simulace má tvrdý strop 1 000 legálních nativních
akcí dohromady. Do stropu patří i vynucené akce. Softmax má teplotu 1
na škále `prior_score` a používá vlastní seedovaný RNG mimo herní RNG.
Po každé simulaci undo obnoví pozici i herní RNG. Dvě simulace začnou
v témže konkrétním vzorkovaném světě a jejich politika použije různé
náhodné volby. Na hranici listu se znovu nedeterminují skryté karty.
Magarena MCTS má strop 1 000 voleb na hráče, znovu losuje skryté karty
pro pokračování a při výhře či prohře zohledňuje i počet voleb.
[Implementace Magarena MCTS](https://github.com/magarena/magarena/blob/master/src/magic/ai/MCTSAI.java)

## Reprodukce

Příkazy se volají z kořene repozitáře. Předpoklady pro Python a model
jsou stejné jako v [README](README.md#spuštění-z-kořene-repozitáře).

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release --target cards_tactical_benchmark
$python = '.venv/Scripts/python.exe'
$bin = 'Cards/artifacts/cpp-priority-build/Release/cards_tactical_benchmark.exe'
$model = 'Cards/artifacts/native-training-anb-500/policy.pv'
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$run = 'Cards/benchmark_suite/leaf_value/runs/my-terminal-study'
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Force $run | Out-Null
```

### Propustnost nativní simulace

```powershell
& $bin --rollout-kernel 40 | Set-Content -Encoding ascii "$run/kernel.csv"
```

Měří 40 opakování na každé kombinaci tří dvojic plných 60karetních
ANB balíků a čtyř seedů. Každé opakování startuje před úvodní volbou
s týmž zamícháním daného seedu. Měří cenu pravidel, politiky a undo bez
stromu a přípravy světa. Druhý softmax běh má dvě simulace na opakování.

### Taktické pozice

```powershell
& $bin --rollout-study $model --iterations 128 --worlds 4 --depth 16 |
    Set-Content -Encoding ascii "$run/tactics.csv"
if ($LASTEXITCODE -ne 0) { throw 'Taktický benchmark selhal.' }
& $python -B $bench rollouts --output $run
```

Měří 38 pravidlově ověřených taktických pozic. Každý režim projde stejných
osm seedů. `hit` určuje očekávaný tah scénáře. Počet pozic s většinou
správných tahů používá podmínku alespoň pěti úspěchů z osmi. Taktické
pozice mají záměrně malé knihovny, proto log počítá i ukončení prázdnou
knihovnou. `advances` zahrnuje strom i následné playouty.

### Párované partie

```powershell
& $python -B $bench matches --model $model --output $run --baseline final-material --iterations 128 --worlds 4 --depth 16 --seeds 4 --jobs 8
```

Sedm kandidátů hraje zvlášť proti `final-material` napříč deseti dvojicemi
ANB balíků, po 80 partiích na kandidáta. Každá dvojice má stejný seed a
prohozené agenty. `--variants` vybere kandidáty a `--candidate-iterations`
umožní snížit jen jejich počet trajektorií. Počty trajektorií jsou ve
výchozím měření stejné. Časy v partiích se měří při souběhu pracovníků.

Pro srovnání při podobném průměrném čase zůstalo materiálu 128
trajektorií a kandidátovi se rozpočet snížil podle naměřeného poměru.
Počet trajektorií je pevný i zde, latence jednotlivých rozhodnutí kolísá.

```powershell
$budgets = [ordered]@{
    'greedy-8' = 120
    'greedy-32' = 108
    'terminal-greedy' = 68
    'terminal-softmax' = 56
    'terminal-softmax-2' = 36
    'softmax-8-2' = 120
    'softmax-32-2' = 96
}
foreach ($trial in $budgets.GetEnumerator()) {
    & $python -B $bench matches --model $model --output "$run/time-$($trial.Key)" --baseline final-material --iterations 128 --candidate-iterations $trial.Value --variants $trial.Key --worlds 4 --depth 16 --seeds 4 --jobs 8
    if ($LASTEXITCODE -ne 0) { throw "Běh $($trial.Key) selhal." }
}
```

## Výsledky

### Propustnost na plných balících

| Politika | Simulace | Akcí na simulaci | Akcí za sekundu | Dohráno |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 480 | 333 | 1,78 mil. | 480 |
| Softmax | 480 | 426 | 2,17 mil. | 480 |
| Softmax dvakrát | 960 | 428 | 2,17 mil. | 960 |

Samotná pokračování stojí v průměru asi 0,187 ms u greedy, 0,196 ms u
jednoho softmaxu a 0,395 ms za dvojici. Při rozpočtu 3 ms to ilustračně
odpovídá asi 16, 15 nebo 7 ohodnoceným listům pro uvedené režimy. Jde
o odhad z ceny samotné simulace bez stromu. Hlouběji rozehraná partie nabízí kratší
zbytky simulací, proto má skutečný IS-MCTS jinou cenu než tento test
od otevření partie.

### Taktické pozice, 128 trajektorií

| Režim | Pozice s většinou úspěchů | Lepší / horší pozice proti materiálu | Úspěchy přes seedy | Medián searchu |
| --- | ---: | ---: | ---: | ---: |
| Materiál | 30 / 38 | — | 242 / 304 | 2,66 ms |
| Greedy 8 | 31 / 38 | 1 / 0 | 250 / 304 | 2,70 ms |
| Greedy 32 | 30 / 38 | 2 / 1 | 243 / 304 | 2,66 ms |
| Do konce, greedy | 22 / 38 | 1 / 11 | 176 / 304 | 3,73 ms |
| Softmax 8, dvakrát | 31 / 38 | 1 / 0 | 250 / 304 | 2,69 ms |
| Softmax 32, dvakrát | 31 / 38 | 2 / 1 | 250 / 304 | 2,78 ms |
| Do konce, softmax | 22 / 38 | 1 / 11 | 177 / 304 | 3,82 ms |
| Do konce, dva softmaxy | 22 / 38 | 1 / 11 | 176 / 304 | 4,68 ms |

Plný greedy dohrál všech 27 096 pokračování. Prázdná knihovna rozhodla
9 675 z nich (35,7 %). U softmaxu rozhodla zhruba 40 %. U odhaleného
Shocku například všech 376 plných greedy pokračování rozhodla knihovna
a očekávaný pass přestal být preferovaný. Ztráty vznikaly i v pozicích,
kde greedy na vyprázdnění knihovny vůbec nenarazil, například v široké
nabídce cílů removalu. Test tedy silně závisí na kvalitě playoutové politiky
i na konstrukci výchozí pozice.

### Párované partie se stejným počtem trajektorií

| Kandidát | Výhry a prohry kandidáta | 95% párovaný interval skóre | Průměrný search kandidáta / materiálu |
| --- | ---: | ---: | ---: |
| Greedy 8 | 47 : 33 | 52,50–65,00 % | 19,50 / 18,54 ms |
| Greedy 32 | 51 : 29 | 58,75–68,75 % | 22,88 / 19,41 ms |
| Do konce, greedy | 46 : 34 | 51,25–63,75 % | 35,22 / 18,81 ms |
| Softmax 8, dvakrát | 46 : 34 | 51,25–63,75 % | 20,16 / 18,64 ms |
| Softmax 32, dvakrát | 49 : 31 | 56,25–66,25 % | 25,65 / 19,57 ms |
| Do konce, softmax | 43 : 37 | 46,25–61,25 % | 41,53 / 18,21 ms |
| Do konce, dva softmaxy | 49 : 31 | 55,00–67,50 % | 64,40 / 18,39 ms |

Celkem 560 partií, bez remíz nebo ukončení limitem. Každý režim hraje
proti samostatné materiálové straně. Tabulka tedy umožňuje porovnat
výsledky proti společnému základu. Surová data, souhrn, propustnost
a taktická sada jsou v `runs/terminal-rollouts-complete/`.

### Párované partie při podobném čase

| Kandidát | Trajektorie kandidáta / materiálu | Průměrný search kandidáta / materiálu | Výhry / prohry / remízy | 95% párovaný interval skóre |
| --- | ---: | ---: | ---: | ---: |
| Greedy 8 | 120 / 128 | 18,40 / 18,48 ms | 47 / 33 / 0 | 52,50–65,00 % |
| Greedy 32 | 108 / 128 | 17,21 / 17,63 ms | 50 / 30 / 0 | 57,50–67,50 % |
| Do konce, greedy | 68 / 128 | 18,31 / 17,84 ms | 43 / 37 / 0 | 48,75–60,00 % |
| Softmax 8, dvakrát | 120 / 128 | 23,36 / 23,32 ms | 45 / 34 / 1 | 50,00–63,13 % |
| Softmax 32, dvakrát | 96 / 128 | 22,79 / 23,45 ms | 47 / 33 / 0 | 53,75–63,75 % |
| Do konce, softmax | 56 / 128 | 16,87 / 18,23 ms | 44 / 36 / 0 | 46,25–63,75 % |
| Do konce, dva softmaxy | 36 / 128 | 16,66 / 17,38 ms | 40 / 40 / 0 | 43,75–56,25 % |

Celkem 560 partií. Každé srovnání má 40 párů a stejné seedy jako hlavní běh.
Intervaly bootstrapujeme ve dvojicích, po matchupech. Krátké pokračování
do 32 kroků má i po snížení rozpočtu nejlepší naměřený výsledek proti
společnému základu. Terminální varianty ve srovnání při podobném čase
nemají rozlišený náskok před materiálem. Měření je v
`runs/terminal-rollouts-128/time-*/` a `runs/terminal-rollouts-complete/time-*/`.
