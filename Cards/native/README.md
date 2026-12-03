# Nativní C++ engine

| Složka | Obsah |
| --- | --- |
| [api/](api/) | C ABI knihovny a spouštění nativních agentů a zápasů |
| [engine/](engine/) | Plochý stav hry, undo, inicializace partie, průchod tahem a zpracování priority |
| [rules/](rules/) | Definice karet, boj, placení many, efekty a nahrazování událostí |
| [ai/](ai/) | Vzorkování skrytých informací, IS-MCTS, heuristické priory a modulární agent |
| [model/](model/) | Encodery stavu a akcí, načítání vah a inference |
| [cli/](cli/) | Spouštění hry, builder příkazů, zobrazení a načítání balíčků |
| [generated/](generated/) | Katalogy pravidel a vlastností pro modely |
| [checks/](checks/) | Nativní C++ testy enginu, agentů a konzole |

CMake lze spustit z [kořene repozitáře](../../CMakeLists.txt) nebo přímo nad
[nativním modulem](CMakeLists.txt). Presety `msvc-x64` a `msvc-release`
se spouštějí z kořene. [Návod k sestavení, testům a hraní](../docs/RUN_CONTROLS.md)

`cli/main.cpp` řídí herní smyčku. `cli/console.cpp` sestaví plán hráče
z legálních akcí a rozhoduje o autopassu. `cli/console_view.cpp` zobrazuje
viditelné zóny a čte aktuální vlastnosti permanentů z enginu. CTest
`cards_console_test` ověřuje builder, autopass, scry, boj a viditelnost.

Běžné sestavení `cards_native` načítá verzované katalogy z `generated/`.
Generátory a testy parity jsou spolu s enginem na větvi `python`.
[Nastavení referenční pracovní kopie](../docs/PROJECT_STRUCTURE.md#python-reference)

## Trénink jednoho Deep Sets v2 modelu

[Audit uložených tréninkových dat](../benchmark_suite/training_data/README.md)
popisuje složení příkladů a případy, které encoder při sběru odmítne.
[Současný postup sběru a tréninku](../benchmark_suite/training_data/TRAINING_PIPELINE.md)
obsahuje i příkazy pro porovnání modelů s veřejnou historií a bez ní.

`Cards/tools/train_native.py` odehraje partie nativním IS-MCTS a uloží
hráčsky viditelné entity a návštěvy kořenových akcí. Cílem policy je
normalizované rozdělení návštěv. Cílem value je skutečný výsledek partie
z pohledu hráče, který rozhodoval. Trénink a export používají NumPy a moduly z Python
reference. Pokud máš referenci jinde, nastav `CARDS_PYTHON_REFERENCE` na
její složku `Cards`.

Z kořene repozitáře lze spustit tento běh. Používá všech deset dvojic
různobarevných ANB balíků, po 500 tréninkových a 50 validačních partiích.
Začínající hráč se střídá. Každá partie přispívá až třemi pozicemi na hráče.
Při přerušení sběru stejný příkaz pokračuje od již uložených bloků.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release
$python = '.\.venv\Scripts\python.exe'
$run = 'Cards/artifacts/native-training-anb-my-run'
& $python -B Cards/tools/train_native.py collect --output "$run/dataset" --games-per-matchup 500 --validation-games 50 --jobs 8 --iterations 32 --worlds 4 --depth 8
& $python -B Cards/tools/train_native.py train --data "$run/dataset" --checkpoint "$run/checkpoint.npz" --model "$run/policy.pv" --epochs 3 --hidden 24
```

Oba kroky používají stejný build DLL. Pokud chceš trénovat ze staršího
datasetu po dalším překladu enginu, předej oběma příkazům jeho původní DLL
přes `--library`. Natrénovaný model načteš přes `--selection neural_puct
--model "$run/policy.pv"`. Schéma 2 pracuje se všemi dvojicemi bez pevně
přiřazených decklistů.

Samotný neuronový prior lze porovnat s heuristickým priorem bez změny
hodnocení listů. Následující příkaz odehraje 1 000 párovaných partií
a uloží výsledky, párovaný interval i počty úspěšných neuronových priorů
a jejich heuristických náhrad do zvoleného výstupního adresáře.
Přepínač `--neural-value` zapne v testované variantě i neuronové hodnocení
listů. Pro porovnání obou režimů použij stejný rozpočet a nový adresář
výsledků.

```powershell
& $python -B Cards/tools/evaluate_native_prior.py --model "$run/policy.pv" --output "$run/prior-evaluation" --pairs-per-matchup 50 --worlds 4 --iterations 128 --depth 16 --jobs 8
```

Benchmarky hodnoty listu, včetně příkazů, rozpočtů a naměřených výsledků,
jsou v [benchmarkové složce](../benchmark_suite/leaf_value/README.md).

## Párované partie proti externímu agentovi

Z kořene repozitáře sestav `cards_native` a spusť například natrénovaný
IS-MCTS s oběma hlavami proti lokálnímu modelu Qwen. Ollama musí běžet
a mít vybraný model dostupný. Turnaj potřebuje jen standardní knihovnu Pythonu.

```powershell
cmake --build --preset msvc-release --target cards_native
$python = '.\.venv\Scripts\python.exe'
$decks = 'Cards/data/decks/arena_anb'
& $python -B Cards/tools/evaluate_external.py --pairs 1 --worlds 4 --iterations 128 --depth 16 --decks "$decks/keep-the-peace.txt" "$decks/aerial-domination.txt" --model Cards/artifacts/native-training-anb-500/policy.pv --output Cards/artifacts/qwen-native-duel --agent $python -B Cards/tools/ollama_mtg_agent.py --model qwen3:8b
```

Bez `--model` hraje nativní strana s heuristickým PUCT. S `--prior-only`
a checkpointem síť určuje prior a listy hodnotí heuristika.
`--backend modular` přepne nativní stranu na modulárního agenta.
Při porovnání více běhů použij stejné balíky, `--seed`, rozpočty a příkaz agenta.
Každý pár drží balíky, seed a začínající sedadlo a prohodí agenty.
Výpis a `games.jsonl` zachycují výsledek a čas externích odpovědí.
`summary.json` počítá skóre z párů, v nichž obě partie skončily výhrou nebo
remízou. Limity zůstanou ve výpisu jako vlastní výsledky. Chybná odpověď
nebo překročení `--timeout` ukončí běh s diagnostikou, bez tahu náhradní politiky.

Vlastní program za `--agent` dostane po řádcích JSON verze 1 s `type: "decision"`,
`id`, `actor` (0 nebo 1), `turn`, `phase`, textovým `view` a polem `actions`.
Každá akce má číselný `kind` z `ActionKind` a textový `label`.
Program vrátí a flushne jeden řádek ve tvaru `{"id":0,"choice":1}`, kde
`choice` je index od nuly v právě nabídnutém menu. Diagnostika patří na stderr.
Proces žije jednu partii. Engine provede jednoznačné kroky sám. Čísla karet
v textu platí v rámci požadavku. Pohled obsahuje vlastní ruku, veřejné zóny,
odhalené karty držené soupeřem a právě viděné scry karty. Balík soupeře,
seed, neveřejné karty soupeře a úplná historie se přes protokol neposílají.

## Lokální duel proti XMage

V tomto duelu řídí pravidla XMage a na druhém sedadle hraje jeho
`COMPUTER_MAD` nebo `COMPUTER_MONTE_CARLO`. Headless klient [mage-bench](https://github.com/GregorStocks/mage-bench/blob/master/doc/architecture.md)
předá pohled našeho hráče do Cards. Nativní search obnoví pracovní stav
ze známých karet, počtů karet v knihovnách a předem známých decklistů.
Skrytý zbytek se vzorkuje uvnitř IS-MCTS. Nativní rozhodnutí se vrací
pomocí identifikátorů legálních voleb XMage. U útoku a bloků skládá
adaptér z jednotlivých voleb celou deklaraci.

První verze podporuje dva hráče, základní země a jednoduché bytosti
z povoleného seznamu v [adaptéru](../tools/xmage_duel.py).
Search vybírá zahrání země, seslání bytosti, pass, útok, blok a podporovaný
discard v cleanupu. Úvodní volba je „hrát první“ a úvodní ruka se drží.
Rekonstrukce search začíná z aktuální pozice bez replaye historie.
Rozdíl v menu, nečekaný požadavek či neúplná pozice běh ukončí s diagnostikou.
Tyto duely jsou vhodné pro ověření mostu a srovnání v této malé sadě karet.

Sestavení vyžaduje JDK 21 a Maven. Z kořene repozitáře spusť jednou následující
příkazy. Ověřená revize mage-bench je `cbc30e40`. Maven staví i katalog karet,
takže první překlad může trvat několik minut.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release --target cards_priority
git clone https://github.com/GregorStocks/mage-bench.git Cards/artifacts/xmage-mage-bench
git -C Cards/artifacts/xmage-mage-bench checkout cbc30e40
Push-Location Cards/artifacts/xmage-mage-bench
mvn -B -ntp '-Dmaven.test.skip=true' -pl 'Mage.Server,Mage.Client.Bridge' -am install
mvn -B -ntp '-Dmdep.outputFile=target/cards-classpath.txt' -pl 'Mage.Server,Mage.Client.Bridge' dependency:build-classpath
Pop-Location
```

Server i klient běží lokálně. Spouštěč je po partii ukončí a ve výstupní
složce uloží `result.json` s výsledkem podle serveru, `decisions.jsonl`
s volbami našeho agenta a protokoly XMage.

```powershell
$python = '.\.venv\Scripts\python.exe'
$decks = 'Cards/data/decks/xmage'
& $python -B Cards/tools/run_xmage_duel.py --xmage Cards/artifacts/xmage-mage-bench --decks "$decks/red-duel.dck" "$decks/green-duel.dck" --output Cards/artifacts/xmage-duel-my-run --start cards --search-args --worlds 4 --iterations 128 --depth 16 --model Cards/artifacts/native-training-anb-500/policy.pv
```

Pokud JDK 21 používáš vedle jiného JDK, předej jeho `java.exe` přes
`--java` před `--search-args`. `--start cpu` přidělí výběr začínajícího
hráče soupeři a oba decklisty lze v druhém běhu prohodit.
`--seed` za `--search-args` řídí Cards search. Skutečné míchání balíčků řídí
XMage. K již běžícímu headless klientovi se lze připojit přímo pomocí
`Cards/tools/xmage_duel.py --bridge-port PORT --decks NÁŠ SOUPEŘ`.

Volba `--opponent mcts --opponent-skill 1 --server-cpus 2` před
`--search-args` zapne vestavěný MCTS XMage. Ve zmíněné revizi mage-bench
padá jeho simulační vlákno při kontrole fronty vzdání. Spouštěč k duelu
přeloží opravený `GameImpl` do výstupní složky. Kontrola vlákna dál platí
pro skutečnou partii a fronta se v simulaci zpracuje na kopii stavu.
V `result.json` je označení opravy a počet simulací soupeře. Podle těchto
údajů lze odlišit varianty při vyhodnocení. Spouštěč ověřuje, že XMage
simulace skutečně provedl.

## Lokální duel proti Magareně

[Magarena 1.96](https://github.com/magarena/magarena/releases/tag/1.96)
je samostatný MTG engine s vlastními herními agenty. Adaptér spustí jeho
pravidla bez GUI a našemu IS-MCTS předá viditelnou pozici a možnosti.
Na druhém sedadle lze vybrat `minimax`, `mcts` nebo `vegas` v režimu
se skrytými informacemi. Platí stejná omezená sada karet jako u XMage.
Magarena používá vlastní pravidla mulliganu a vlastní herní náhodu.

Rozbal `Magarena-1.96.zip` do `Cards/artifacts/magarena-runtime`. Příkaz
spusť z kořene repozitáře. `--java` ukazuje na Java 8 pro původní Magarenu
a `--javac` na překladač s podporou `--release 8`, například z JDK 21.

```powershell
$python = '.\.venv\Scripts\python.exe'
$jdk = Get-ChildItem Cards/artifacts/xmage-sdk -Directory -Filter 'jdk-21*' | Select-Object -First 1
$javac = Join-Path $jdk.FullName 'bin/javac.exe'
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
$deck = 'Cards/data/decks/xmage/red-duel.dck'
& $python -B Cards/tools/run_magarena_duel.py --magarena Cards/artifacts/magarena-runtime/Magarena-1.96 --java $java8 --javac $javac --decks $deck $deck --output Cards/artifacts/magarena-my-duel --model Cards/artifacts/native-training-anb-500/policy.pv --opponent minimax
```

Spouštěč ukládá `result.json`, volby Cards a diagnostiku. V souhrnu
`winner: 0` označuje Cards a `winner: 1` Magarenu. Volby `--seed`,
`--start cpu`, `--level` a `--threads` umožňují opakovat duel a měnit
rozpočet soupeře.

## Taktický benchmark IS-MCTS

Příkazy spouštěj z kořene repozitáře. `--verify` vypíše scénáře
scheduleru a ověří všechna taktická zadání. `--summary` vypíše tabulku
zásahů očekávané akce pro každou pozici a průměrný čas rozhodnutí pro každý režim.
Sloupec `scheduler` hodnotí první skutečně zahranou akci a do času zahrnuje
zkoušku odložitelnosti. Pokračování do M2 ověřuje `--verify`.
`--matches` vypíše 24 párovaných zápasů proti Modularu a jejich souhrn.
Každý pár používá stejné balíky, seed i sedadlo IS-MCTS. Sloupce uvádějí
výsledek, počet searchů a celkový čas partie pro běžný IS-MCTS a pro scheduler.
Poslední sloupec uvádí přímo přeskočené searche v M1 a M2.
`--head-to-head` hraje scheduler přímo proti běžnému heuristickému PUCT.
Při `--seeds 10` odehraje 200 partií přes všech deset různobarevných dvojic
ANB balíků. V každém páru zůstanou balíky, seed i začínající sedadlo stejné
a agenti si vymění strany. Oba agenti mají rozpočet 4 světy, 128 trajektorií,
hloubku 16 a 8 dodatečných kroků na dořešení rozehrané situace. Výpis uvádí
výhry pro každou kombinaci balíků, remízy, nedohrané hry a počty párů,
ve kterých jeden agent vyhrál na obou stranách.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release --target cards_tactical_benchmark
$bench = '.\Cards\artifacts\cpp-priority-build\Release\cards_tactical_benchmark.exe'
& $bench --verify
& $bench --summary --iterations 128
& $bench --matches
& $bench --head-to-head --seeds 10
```

Pro experimenty se skrytými informacemi jsou dostupné tyto příkazy.
`--belief` vypisuje na pozicích s Glintem pokrytí Shocku, shodu rukou
a vybranou akci pro 4, 16 a 32 světů. Varianta `shuffled` používá stejný
pool jako cyklický průchod a promíchá pořadí při každém novém průchodu bez
opakování. Při živé historii používá standardní replay.
`--paired-glint` v každém přijatém světě přidělí stejný počet trajektorií
akci pass i okamžitému Glintu. Obě akce začínají ze stejného vzorku se stejnou
výchozí pozicí generátoru náhody. Po kořenové akci pokračuje běžný search.
Výpis rozlišuje světy se Shockem v ruce a bez něj, průměrnou hodnotu
a terminální výsledky trajektorií. Samostatně ukazuje volbu podle návštěv
a porovnání průměrných hodnot z běžného a párového běhu.
`--oracle` porovnává v párovaných zápasech dva samplery z aktuální pozice
bez ověřovacího replay. Oracle při vzorkování zachová skutečnou ruku soupeře
a obě knihovny dál vzorkuje. Běžný model obnovuje i skrytou ruku. Hráčská
pozorování a recall v obou bězích vycházejí ze skutečně dostupné informace.
`--shuffle-worlds` porovnává promíchaný a cyklický průchod s běžným
replayem a stejným počtem světů v celých partiích.
`--larger-pool` při stejném celkovém počtu trajektorií porovnává
produkční sampler s požadavkem na 16 a 4 světy.
`--oracle-vs-history` přidává praktické srovnání s produkčním samplerem
s replayem, takže se v tomto běhu současně liší dva aspekty vzorkování.
Tyto experimentální režimy jsou volitelné a nejsou součástí výchozí hry.

```powershell
& $bench --belief
& $bench --paired-glint
& $bench --oracle --seeds 5
& $bench --oracle-vs-history --seeds 5
& $bench --shuffle-worlds --seeds 5
& $bench --larger-pool --seeds 5
```

`--root-value-study` porovnává v taktické sadě nejnavštěvovanější akci,
akci s nejvyšším průměrem a akci s nejvyšším dostatečně prozkoumaným průměrem.
Tabulka uvádí počet zásahů i neshod s volbou podle návštěv. Varianta
`ismcts_root_value` mění pouze finální volbu akce. Vyžaduje alespoň osm
návštěv a alespoň osminu návštěv vedoucí akce, zaokrouhlenou nahoru. Při
shodě hodnot má přednost více navštívená akce. `--root-value-matches` ji
hraje proti standardní volbě podle návštěv se stejnými čtyřmi světy,
128 trajektoriemi a hloubkou 16. Při 50 seedech pro každou kombinaci se
odehraje 1 000 partií. Výchozí agent používá dál volbu podle návštěv.

```powershell
& $bench --root-value-study --iterations 128 --worlds 32 --depth 16
& $bench --root-value-matches --seeds 50
```

Bez `--summary` se taktická měření vypíšou jako CSV po jednotlivých seedech.
Obsahují očekávanou a vybranou akci, jejich výchozí heuristické priory,
návštěvy, průměry hodnot, počet světů, posuny a čas jednoho searchu.
Akce jsou zapsané jako `druh/zdroj/cíl/varianta/druhý_cíl/karta_nákladu`.

Sada používá osm pevných seedů. Výchozí hloubka je osm a počet světů čtyři.
Delší horizont lze zkusit přes `--depth 24` a více světů přes `--worlds 16`.
Sada porovnává UCT,
heuristický PUCT a heuristický PUCT s wideningem. Mezi pozicemi je výběr
blokujícího cíle pro Rabid Bite, posílení v reakci na vlastní Bite,
pořadí Ogre Battledriver a Nest Robber, útok s Tactical Advantage,
odložení Glintu a ponechání many na Counterspell.

Delší scénáře zahrnují seslání Raid Bombardment nebo Angelic Guardian před
deklarací útočníků, posílení až po triggeru Raid Bombardment, rozhodnutí
mezi trikem při bloku a sesláním tvora po boji, rezervaci many na Murder
proti soupeřovu útoku v dalším tahu a bojový trik, který odstraní
létající hrozbu a připraví vítězný útok o kolo později.
Test s Opt ukazuje výhodu čekání na end step soupeře při hrozbě
Rabid Bite, na kterou je potřeba nechat manu na Counterspell.

| Nový checkpoint | Co rozhoduje o výsledku |
| --- | --- |
| `combat/remove-blocker-before-declaration` | Shock na Typhoid Rats před deklarací bloků otevře smrtící útok. Po deklaraci Baloth zůstává blokovaný a bez trample soupeře nezasáhne. |
| `stack/counter-lethal-instead-of-bait` | Ze dvou Shocků na stacku je potřeba zrušit ten mířící na hráče se 2 životy. Druhý zabije pouze tvora. |
| `sequence/bounce-own-archer-for-lethal` | Unsummon vrátí vlastního Skeleton Archer do ruky. Jeho opětovné seslání v M2 zpřístupní poslední bod zranění. |
| `trigger/archer-damage-to-player` | Ze stejné sekvence vznikne samostatná volba cíle triggeru. Zásah do soupeře vyhraje, zásah do Typhoid Rats pouze odstraní tvora. |
| `sequence/sweep-before-hasty-attacker` | Supreme Verdict musí vyčistit stůl dřív, než přijde Nest Robber s haste. Opačné pořadí zničí vlastního útočníka. |
| `combat/block-lifelink-for-return-lethal` | Fencing Ace zastaví Charmed Stray v boji dřív, než lifelink přidá soupeři život. Většího Nest Robbera lze pustit, aby Windstorm Drake příští tah útočil za přesně smrtící zranění. |
| `removal/kill-lord-instead-of-attacker` | Murder na tapnutého Goblin Trashmaster sníží součet zranění tří útočníků ze šesti na tři. Po zabití jediného tokenu zbývají čtyři smrtící body. |
| `scry/bottom-land-to-draw-lethal` | Opt vidí Plains. Po jejím odsunutí dostane agent Shock, protože všechny ostatní karty v testovací knihovně jsou Shocky. |
| `mana/pay-green-around-lethal-shock` | Mutagenic Growth za zelenou manu přežije soupeřův odhalený Shock do hráče. Platba dvěma životy dovolí soupeři vyhrát ještě před vyhodnocením posílení. |

Experimenty `--search ismcts-delay-tiebreak` a
`--search ismcts-delay-prior --selection heuristic_puct` řeší načasování
v kořeni vlastní první hlavní fáze. U netargetovaných permanentů
porovnají krátké linie přes stejné deklarace boje se sesláním před a po
boji. Ve zkoušce se na prioritě předává a neznámé karty se nahradí
základní zemí. Překročení limitu nebo nejednoznačné pokračování znamená,
že akce nedostane preferenci k odložení.

Tie-break upřednostní pass v toleranci `0.02` od nejlepší dostatečně
navštívené hrany, pokud by jinak vyhrálo odložitelné seslání. Priorová
varianta sníží jeho váhu na polovinu před přepočtem pravděpodobností.
Benchmark obě varianty porovnává proti heuristickému PUCT a zahrnuje
minimální páry s odtapnutým a tapnutým útočníkem.

Režim `--search ismcts-scheduled` v konzoli a `SearchBackend::ismcts_scheduled`
v nativním zápase používá běžnou volbu IS-MCTS. Pokud zkouška odložitelnosti
schválí vybrané seslání v M1, uloží agent jeden závazek pro M2. Závazek
nahrazuje další search jen při volbě mezi odloženou akcí a passem. Bojové
volby a reakce dál vybírá agent. Deklarace útočníků a bloků sama závazek
neruší. Po bloku se závazek ruší při změně životů nebo při změně bojiště
způsobené bojovým zraněním, například při ztrátě tvora. Pouhé označené
zranění je součást běžného boje. Závazek ruší také seslání reakce,
nová položka na stacku a přesun rezervované karty. Při provedení se
legálnost a mana ověří v aktuální nabídce M2. Další smysluplná akce v menu
vrátí rozhodnutí searchi.

`--verify` kontroluje legálnost a důsledky konkrétních správných i chybných
pokračování, závazky scheduleru a shodu searchu po výměně skryté karty mezi
rukou a knihovnou.
Stejnou kontrolu spouští CTest `cards_tactical_fixtures`. Každé rozhodnutí
se měří na předem připravené pozici. Očekávané akce vycházejí z cílů scénářů,
například vyhrát v tomto boji nebo zachovat obranu proti známému Shocku.
