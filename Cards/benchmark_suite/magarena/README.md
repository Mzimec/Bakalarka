# Časově párované duely proti Magareně

Benchmark používá [oficiální Magarenu 1.96](https://github.com/magarena/magarena/releases/tag/1.96)
s volbou MCTS bez přístupu ke skutečným skrytým kartám. Její úroveň 1
dává hledání přibližně jednu sekundu na rozhodnutí s více možnostmi.
Používáme jedno simulační vlákno. Magarena může ukončit vyřešené
hledání dříve a práce rozběhnutá před limitem může doběhnout po něm.
Její rollout končí výsledkem hry nebo stropem 1 000 voleb na hráče.

Cards porovnáváme ve třech variantách. Starý a nový Deep Sets checkpoint
vedou PUCT a hodnotí listy. UCT s uniformním rolloutem dohrává list
náhodnými legálními akcemi a používá rollback. Cards má ve všech třech
variantách osm vzorkovaných světů, hloubku 16 a jednu sekundu na celou
externí volbu. V původním běhu se čas deklarace útoku či bloku dělil
mezi jednotlivé nativní volby. Nativní search kontroluje limit mezi
trajektoriemi.

Herní pravidla a stav partie řídí Magarena. Oba hráči používají její
mulligan a při úvodním scry nechávají kartu nahoře. Cards vybírá
z legálních zahrání, včetně zemí, které může interní AI Magareny
ze svého menu vyřadit. Cards dostává viditelný stav v podporovaných volbách a obsah
decklistů pro vzorkování. Projekce nevede průběžnou hráčskou historii
pro nativní search ani pro síť. Červený a zelený testovací decklist jsou
syntetické balíky s omezenou sadou karet podporovaných adaptérem.
Každý seed hrajeme dvakrát s prohozeným začínajícím hráčem a pokrýváme
obě přiřazení barev i obě zrcadla.

## Spuštění

Z kořene repozitáře po sestavení `cards_native`. Java 8 spouští
Magarenu, `javac` potřebuje podporu přepínače `--release 8`.

```powershell
cmake --build --preset msvc-release --target cards_native
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
$out = 'Cards/benchmark_suite/magarena/runs/my-mcts-level1-32'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/magarena/bench.py --java $java8 --output $out --pairs-per-deck-order 4 --jobs 4
```

Čtyři páry pro každé ze čtyř přiřazení decklistů dávají 32 partií
na variantu, celkem 96. `games.jsonl` zachovává výsledek nebo konkrétní
chybu každé partie. `summary.json` uvádí skóre s půlbodem za remízu,
95% bootstrapový interval přes páry, počty predikcí a skutečné náklady
rozhodování. Průměr Magareny na volání zahrnuje i rychlé vynucené
volby. Součet sekund na partii ukazuje využitý čas na každé straně.

## Naměřený běh

`runs/mcts-level1-32-final/` obsahuje 96 dokončených partií bez chyb
a remíz. Běh trval 19 min 44 s se čtyřmi souběžnými duely.
Oba modely v partii skutečně poskytovaly priory i hodnoty listů.

| Cards proti Magareně MCTS | Výhry – prohry | Skóre a 95% párovaný interval | Cards / Magarena, s hledání za partii | Trajektorie Cards na search |
|---|---:|---:|---:|---:|
| Starý PUCT | 14 – 18 | 43,8 % (31,3–59,4 %) | 14,11 / 14,14 | 7 593 |
| Nový PUCT | 18 – 14 | 56,3 % (40,6–71,9 %) | 17,02 / 17,50 | 7 139 |
| UCT s uniformním rolloutem | 21 – 11 | 65,6 % (50,0–81,3 %) | 34,69 / 27,86 | 18 210 |

Průměr Cards na search vyšel 996–999 ms. U UCT byl součet měřeného
hledání za partii na straně Cards o 24,5 % vyšší než na straně
Magareny. Stejná sekunda na volbu vede k různému součtu podle počtu
rozhodnutí a podle dříve vyřešených voleb Magareny.

Při párování výsledků podle seedů, balíků a začínajícího hráče získal UCT
proti Magareně o 9,4 procentního bodu vyšší skóre než nový PUCT.
Párovaný 95% interval rozdílu je −3,1 až +25,0 bodu. Nový PUCT získal
o 12,5 bodu vyšší skóre než starý, s intervalem −6,3 až +28,1 bodu.
Tyto rozdíly se vztahují na omezené decklisty a projekci adaptéru.

## Časová křivka a srovnání počtu simulací

Magarena zůstává na úrovni 1 s jedním simulačním vláknem. Cards mění
čas na celou externí volbu nebo celkový počet trajektorií této volby.
V časové křivce a potvrzovací sérii se rozpočet deklarace dělil mezi
jednotlivé bytosti. Při shodném počtu trajektorií se cena a délka
jedné trajektorie mezi enginy mohou lišit.

`--magarena-telemetry` zapíná existující herní log Magareny. Její čítač
`sims` počítá vstupy do aktualizace stromu. Zahrne i závěrečnou
aktualizaci po vypršení limitu, která už nemusí spustit dohrání.
Vynucené volby tento řádek logu nevytvoří. Vzor `cheat=false` ověřuje
použití běžného MCTS. Magarena nemá nastavený pool osmi světů. Před
neterminálním rolloutem znovu dosadí soupeřovu skrytou ruku a zamíchá
obě příslušné části knihoven. Osm světů je rozpočet naší strany.

```powershell
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
$tool = 'Cards/benchmark_suite/magarena/bench.py'
$runs = 'Cards/benchmark_suite/magarena/runs'
$common = @('--java', $java8, '--jobs', '3', '--magarena-telemetry')
& .venv/Scripts/python.exe -B $tool @common --output "$runs/my-uct-time-curve" --seed 3040 --pairs-per-deck-order 1 --uct-times-ms 50 100 250 500 1000
```

Jeden pár na každé přiřazení balíků dává osm partií na čas a 40 pro
celou křivku. S jediným párem na přiřazení nelze získat rozptyl
stratifikovaného bootstrapu. Pro kontrolu počtu trajektorií použij
`--uct-iteration-budgets N` a nový výstupní adresář. `N` odvoď z
měřeného počtu aktualizací za sekundu na straně Magareny.

Pro potvrzovací sérii vyber jeden rozpočet na základě pilotu a použi
nové seedy. `--pairs-per-deck-order 25 --sprt` dává 200 partií.
SPRT testuje pravděpodobnost výhry Cards 2:0 mezi páry, které skončily
2:0 nebo 0:2, s body 50 % a 65 %. Pár 1:1 log-věrohodnost nemění.
Souhrn uvádí první překročení hranice i konečný stav celé pevné
série. Skóre všech her a jeho interval zůstávají v hlavním souhrnu.

### Výsledek časové křivky

`runs/uct-time-curve/` má osm partií na bod a stejných osm kombinací
seedů, decklistů a začínajících hráčů. Magarena má na všech bodech
rozpočet jedné sekundy. Všechny partie skončily výhrou nebo prohrou.

| Čas na rozhodnutí Cards | Výhry – prohry UCT | Trajektorie Cards na search | Cards / Magarena, s hledání za partii |
|---|---:|---:|---:|
| 50 ms | 3 – 5 | 664 | 1,44 / 22,94 |
| 100 ms | 5 – 3 | 1 308 | 2,08 / 20,46 |
| 250 ms | 5 – 3 | 3 328 | 6,25 / 24,09 |
| 500 ms | 4 – 4 | 7 767 | 8,26 / 15,24 |
| 1 000 ms | 6 – 2 | 14 757 | 20,60 / 20,60 |

Telemetrie obsahuje 885 vyhledávání Magareny. Z 808 vyhledávání
dlouhých alespoň 900 ms vyšlo 315,6 aktualizace stromu za sekundu,
s mediánem 140 aktualizací na jedno takové vyhledávání. Pro následnou
sérii jsme zaokrouhlili agregovanou rychlost na 316 a nastavili Cards
316 trajektorií na celou volbu. Magarena dál používá sekundový limit.
Pro běh `runs/uct-equal-work-200/` použij `--seed 5040 --jobs 4
--pairs-per-deck-order 25 --uct-iteration-budgets 316 --sprt`.

### Potvrzovací série na nových seedech

Všech 200 partií skončilo bez chyby nebo remízy. UCT vyhrál 90 a
prohrál 110, skóre 45,0 % s párovaným 95% intervalem 38,0–52,0 %.
Čtyři přiřazení decklistů dodala po 50 partiích. Výhry Cards byly
35 v červeném zrcadle, 26 s červenou proti zelené, 19 se zelenou
proti červené a 10 v zeleném zrcadle.

Každé z 5 435 hledání Cards provedlo přesně 316 trajektorií a
průměrná latence byla 34,95 ms. Magarena provedla v průměru 193,6
aktualizace na zaznamenaný search. Jejích 4 686 vyhledávání s délkou
alespoň 900 ms dalo 204,6 aktualizace za sekundu. Hodnota 316 tedy
reprezentuje kalibraci z pilotu. V potvrzovací sérii vyšel součet
hledání za partii 0,95 s pro Cards a 23,96 s pro Magarenu.

Ze 100 párů vyhrál Cards 28 poměrem 2:0, Magarena 38 a 34 bylo 1:1.
Poměr log-věrohodností skončil na −6,21. První překročení hranice po
48 párech podpořilo hypotézu 50 % rozhodnutých párů proti hypotéze
65 %. Čtyři souběžné duely potřebovaly celkem 27 min 5 s.

## Celé deklarace v IS-MCTS

IS-MCTS v konzoli, v nativních zápasech a v projekci Magareny vybírá
celou sestavu útočníků nebo úplné přiřazení blokařů jedním searchem.
Deklarace zabere jeden krok stromu. Zvolené mikrokroky se aplikují
v pořadí vyžadovaném pravidly a závěrečný krok potvrdí deklaraci.
Rozdělování bojového poškození má dál vlastní rozhodnutí.

Do 64 kombinací generátor vytvoří všechny legální deklarace. U
větších nabídek sestaví nejvýš 64 různých úplných plánů, včetně krajních
variant. Kandidáti vznikají z legálních voleb jednotlivých bytostí a
deterministického vzorkování. Naučený PUCT sčítá logity dílčích akcí
vyhodnocených ze stejné pozice a normalizuje prior přes celé plány.
Stávající export tréninkových statistik nadále používá jednotlivé akce,
aby jeho action encoder dostával údaje ve stávajícím formátu.

Párované zelené zrcadlo používá stejná otevření pro celé plány a pro
postupný výběr. Obě varianty mají 316 trajektorií na celou externí volbu.

```powershell
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/magarena/bench.py --java $java8 --output Cards/benchmark_suite/magarena/runs/my-green-combat-plans-316 --seed 5115 --pairs-per-deck-order 4 --jobs 4 --deck-orders green/green --uct-iteration-budgets 316 --compare-combat --magarena-telemetry
```

### Pilot zeleného zrcadla

`runs/green-combat-plans-316/` obsahuje čtyři páry se stejnými seedy a
prohozeným začátkem v každé variantě. Cards hrál UCT s uniformním
priorem, 316 trajektoriemi, osmi světy a hloubkou 16. Magarena MCTS
měla jedno vlákno a sekundový limit na vyhledávání.

| Deklarace | Výhry Cards : Magarena | Čas na deklaraci (průměr / medián) | Počet měřených deklarací |
|---|---:|---:|---:|
| Celá sestava nebo přiřazení | 1 : 7 | 17,37 / 16,54 ms | 80 |
| Postupně po bytostech | 2 : 6 | 14,76 / 12,99 ms | 70 |

V každé externí volbě s vyhledáváním bylo skutečně 316 trajektorií.
Do časů deklarace se počítají jen vnější volby útočníků a blokařů.
Všech 16 partií skončilo bez chyby. Zápasy vytvořily různé bojové
pozice, takže časy popisují průběh partií. Vzorek je příliš malý na
závěr o změně herní síly.

### Čas na stejné bojové pozici

Samostatný test přes `NativeSearch` v Release buildu vytvořil pro každé
měření čerstvou kopii stejné pozice na pátém tahu. Na bojišti se střídaly
Rumbling Baloth a Gigantosaurus, oba hráči měli 20 životů a v knihovnách
byly jen lesy. Nastavení bylo 316 trajektorií, osm světů a hloubka 16.
Po jednom zahřátí následovalo osm párových měření s různými seedy a
střídáním pořadí variant. Čas zahrnuje volbu a provedení deklarace,
projekce před měřením zůstává mimo interval.

| Pozice | Celé deklarace (medián) | Postupný výběr (medián) |
|---|---:|---:|
| 2 potenciální útočníci, 2 obránci | 11,24 ms | 10,64 ms |
| 6 potenciálních útočníků, 3 obránci | 13,65 ms | 6,27 ms |
| 3 blokaři proti 2 útočníkům | 9,00 ms | 7,91 ms |
| 6 blokařů proti 4 útočníkům | 8,22 ms | 6,59 ms |

V každém měření obě varianty dokončily všech 316 trajektorií a vrátily
celou deklaraci. Volba celé deklarace spotřebuje v jedné trajektorii
jeden krok hloubky, takže při stejném rozpočtu trajektorií může simulovat
až do pozdější fáze. Samotné měření neodděluje tuto práci od ceny
vygenerování a prohledání kandidátů.

## Průzkumná konstanta UCT a robust-max

V oficiálním JARu Magareny 1.96 je hodnota parametru `min_sim` bez
přepínače JVM rovna `Integer.MAX_VALUE`. Robust-max je v benchmarku
vypnutý. Finální tah obvykle vyhrává návštěvami a prokázaná výhra
dostane bonus 1 000 000. Počítadlo `sims` se při každém novém
hledání nuluje. V sérii `uct-equal-work-200` mělo 2 704 z 5 073
vyhledávání kladné `cached`. Přes všechna hledání byl průměr 61,86
uložené návštěvy. `sims` počítá nové aktualizace, jejichž počet se
může lišit od počtu dokončených rolloutů.
[Zdroj MCTSAI](https://raw.githubusercontent.com/magarena/magarena/master/src/magic/ai/MCTSAI.java)

Cards používá pro původní UCT koeficient √2 na škále [−1, 1]. Volba
`uct-c04` použije koeficient 0,8 na stejné škále, tedy 0,4 po převodu
na [0, 1]. V obou případech určuje argument logaritmu počet
příležitostí pro konkrétní akci v nasamplovaných světech.

`uct-robust` ukládá vedle skutečného návratu a počtu návštěv zvláštní
odhad pro výběr ve stromě. Když počet návštěv následné hrany překročí
16 a dosavadní maximum pro nadřazenou hranu, převezme její odhad.
Pokud jedna hrana prokazatelně vede do různých informačních uzlů,
výběr používá běžný průměr. `uct-c04-robust` skládá obě změny.
Finální volba ve všech čtyřech variantách používá skutečný počet návštěv
a při shodě skutečnou průměrnou odměnu.

```powershell
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/magarena/bench.py --java $java8 --output Cards/benchmark_suite/magarena/runs/my-uct-backup-exploration-316 --seed 6540 --pairs-per-deck-order 2 --jobs 4 --deck-orders red/red green/green --uct-iteration-budgets 316 --uct-style uct-uniform uct-c04 uct-robust uct-c04-robust --magarena-telemetry
```

Pilot `runs/uct-backup-exploration-pilot-316/` má osm partií na
variantu. Vždy dva seedy na zrcadlo, oba začátky, osm světů, hloubka 16
a úplné deklarace boje. Rozpočet činí 316 trajektorií na hledání.
Magarena MCTS hrála na úrovni 1 s jedním vláknem. Překlopení vůči
výchozímu UCT porovnává výsledky se stejným přiřazením balíků, seedem
a začínajícím hráčem.

| Varianta | Výhry v červeném | Výhry v zeleném | Prohra → výhra / výhra → prohra | Průměr Cards, ms na search |
|---|---:|---:|---:|---:|
| Výchozí UCT | 2/4 | 3/4 | — | 20,72 |
| C = 0,4 | 1/4 | 1/4 | 1 / 4 | 22,51 |
| Robust-max | 2/4 | 3/4 | 2 / 2 | 20,20 |
| C = 0,4 + robust-max | 2/4 | 3/4 | 1 / 1 | 18,34 |

Všech 32 partií doběhlo bez chyby. Vzorek je příliš malý k potvrzení
rozdílu v herní síle. Pro samostatnou potvrzovací sérii vyber jednu
variantu přes `--uct-style`, použij nový seed a `--sprt`.

### Větší párovaná série

Série `runs/uct-backup-exploration-mirrors-128/` má 32 partií na
variantu, 16 v červeném a 16 v zeleném zrcadle. Používá nové seedy
od 7120, osm seedů na zrcadlo a oba starty. Nativní knihovna a JAR
mají stejné SHA-256 jako v pilotu. Cards měl 316 trajektorií na
hledání, osm světů, hloubku 16 a úplné deklarace boje. Magarena MCTS
hrála na úrovni 1 s jedním vláknem a sekundovým časovým rozpočtem.

```powershell
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B Cards/benchmark_suite/magarena/bench.py --java $java8 --output Cards/benchmark_suite/magarena/runs/my-uct-backup-exploration-mirrors-128 --seed 7120 --pairs-per-deck-order 8 --jobs 6 --deck-orders red/red green/green --uct-iteration-budgets 316 --uct-style uct-uniform uct-c04 uct-robust uct-c04-robust --magarena-telemetry
```

| Varianta | Výhry v červeném | Výhry v zeleném | Výhry–prohry–remízy | Prohra → výhra / výhra → prohra | Rozdíl skóre v p. b. [95% interval] | Průměr Cards, ms na search |
|---|---:|---:|---:|---:|---:|---:|
| Výchozí UCT | 12/16 | 6/16 | 18–14–0 | — | — | 27,88 |
| C = 0,4 | 11/16 | 4/16 | 15–17–0 | 2 / 5 | −9,4 [−18,8 až +0,0] | 28,99 |
| Robust-max | 12/16 | 5/16 | 17–15–0 | 4 / 5 | −3,1 [−21,9 až +15,6] | 28,90 |
| C = 0,4 + robust-max | 14/16 | 6/16 | 20–12–0 | 4 / 2 | +6,2 [−9,4 až +25,0] | 28,53 |

Rozdíl skóre se počítá vůči výchozímu UCT na stejném decklistu, seedu
a startu. Remíza má váhu 0,5. Interval vznikl bootstrapem 12 000 výběrů
se seedem 7120. Oba starty jednoho seedu tvoří jeden blok a každý
decklist se vzorkuje samostatně. Časy jsou průměry z celých zápasů
a zahrnují i rozdílné pozice, ke kterým jednotlivé varianty došly.

Všech 128 partií skončilo bez chyby. Běh trval 12,7 min při šesti souběžných partiích.

## Nové aktualizace Magareny, návštěvy z cache a časné výhry

Rozbor spojuje 328 partií z `uct-equal-work-200` a
`uct-backup-exploration-mirrors-128`. Magarena 1.96 používá běžné
MCTS se skrytými kartami, jedno simulační vlákno a úroveň 1.
Statistiky pokrývají volby, které skutečně spustily její MCTS.

Magarena uchovává podstrom se statistikami. `cached` je počet návštěv
kořene při zahájení nové volby. `sims` počítá nová volání aktualizace
stromu. Je to aproximace nových trajektorií, protože závěrečná
aktualizace může proběhnout bez dohrání. Označení vybraného tahu
`win` značí, že Magarena považuje výhru za vyřešenou. Hledání pak může skončit před limitem.
[Zdroj MCTSAI](https://raw.githubusercontent.com/magarena/magarena/master/src/magic/ai/MCTSAI.java)

| Hledání Magareny | Počet | Nové aktualizace, průměr / medián | Medián návštěv z cache | Medián času |
|---|---:|---:|---:|---:|
| Všechna | 9 314 | 205,8 / 119 | 16 | 1 003 ms |
| Alespoň 900 ms | 8 583 | 219,5 / 125 | 19 | 1 003 ms |
| Alespoň 900 ms, bez návštěv z cache | 4 075 | 235,1 / 121 | 0 | 1 004 ms |
| Alespoň 900 ms, s návštěvami z cache | 4 508 | 205,3 / 128 | 95 | 1 003 ms |
| Pod 900 ms, vybraná výhra, bez návštěv z cache | 284 | 70,8 / 51 | 0 | 174 ms |
| Pod 900 ms, vybraná výhra, s návštěvami z cache | 447 | 28,4 / 1 | 57 | 3 ms |

Návštěvy z cache mělo 4 955 hledání z 9 314. Všech 731 hledání pod
900 ms mělo u vybraného tahu `win`. U 310 z 447 časných výher s cache
proběhla jediná nová aktualizace. V dlouhých hledáních vyšel medián
134 aktualizací při volbě útočníků a 171 při volbě blokařů.
Jde o skupiny různých pozic. Úsporu proti vypnuté cache by měřila
samostatná ablace na stejných pozicích.

Projekce pro Cards skládá nový snímek při každé volbě. Tato čísla
popisují cache a detekci výhry v Magareně. Přenos pořadí akcí Cards
byl měřen v nativní aréně s vlastní historií rozhodnutí.

```powershell
$root = 'Cards/benchmark_suite/magarena'
& .venv/Scripts/python.exe -B "$root/analyze_telemetry.py" "$root/runs/uct-equal-work-200" "$root/runs/uct-backup-exploration-mirrors-128"
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B "$root/bench.py" --java $java8 --output "$root/runs/my-uct-magarena-cache-terminal-8" --seed 7221 --pairs-per-deck-order 2 --jobs 4 --deck-orders red/red green/green --uct-iteration-budgets 316 --magarena-telemetry
& .venv/Scripts/python.exe -B "$root/analyze_telemetry.py" "$root/runs/my-uct-magarena-cache-terminal-8"
```

Osm nových kontrolních partií v adresáři
`runs/uct-magarena-cache-terminal-8/` dalo 239 logovaných hledání. U 222
hledání od 900 ms vyšel průměr 263,8 a medián 134 nových aktualizací. Časných
výher bylo 17, z toho 10 s návštěvami z cache. Cards v tomto kontrolním běhu
používal výchozí UCT a přesně 316 trajektorií na hledání.

## Stejný sekundový rozpočet s čítačem aktualizací stromu

`--compare-sims` zapíná měření výchozího uniformního UCT v Cards.
Počítá jeden vstup do stromu za pokus. Čas zkontroluje po průchodu
stromem a před vyhodnocením listu. Po vypršení limitu zaúčtuje vstup
do stromu a obnoví stav bez hodnoty do backpropagace. Kvůli návratu
legálního searchem vybraného tahu dokončí vždy alespoň jednu trajektorii.
Počet dokončených trajektorií a počet spuštěných rolloutů se vykazují
samostatně. Pokud průchod sám ukončí partii, vyhodnotí se výhra nebo
prohra přímo.

Pilot použil dvě párované série po osmi partiích, červené a zelené
zrcadlo, oba začátky a čtyři souběžné duely. Cards používal 8 světů,
hloubku 16 a úplné deklarace boje. Magarena 1.96 běžela na úrovni 1
s jedním simulačním vláknem. Čas Magareny pochází z logu jejího searchu.
Čas Cards zahrnuje projekci a přípravu rozhodnutí v adaptéru.

| Série | Engine | Hledání od 900 ms | Aktualizace, průměr / medián | Aktualizace za sekundu |
|---|---|---:|---:|---:|

| Pojistka 100 000 | Cards | 146 | 18 151,6 / 13 188 |
| Pojistka 100 000 | Magarena | 124 | 548,9 / 150,5 |
| Pojistka 1 000 000 | Cards | 407 | 15 484,4 / 12 670 |
| Pojistka 1 000 000 | Magarena | 360 | 400,9 / 251 |

V druhé sérii všech 407 hledání Cards doběhlo k časovému limitu.
Celkem šlo o 6 302 156 vstupů do stromu, 6 301 749 dokončených
trajektorií a 3 753 064 spuštěných rolloutů. K ostatním dokončeným
trajektoriím stačilo vyhodnotit terminální stav dosažený ve stromě.
Hledání Cards mělo medián 1 001,1 ms a medián 12 669 dokončených
trajektorií. U Magareny jsou aktualizace čtené z `sims`. Dva její
časné konce s označenou výhrou byly pod prahem 900 ms.

Surová data jsou v `runs/uct-equal-clock-sims-8` a
`runs/uct-equal-clock-sims-8-high-cap`. Poměr počtu aktualizací
ovlivňují rozdílné pozice, délka průchodu stromem i podíl terminálních
listů a rolloutů. Při shodném limitu tak měříme propustnost této
pracovní jednotky v dosažených pozicích.


V první sérii dosáhla jedna volba Cards stropu 100 000 trajektorií
už za 412 ms. V tabulce je mimo skupinu od 900 ms. Druhá série používá
zvýšený strop 1 000 000 a nové seedy. Hledání, která Magarena ukončila
dříve pro vyřešenou výhru, zůstávají v původních logách.

```powershell
$root = 'Cards/benchmark_suite/magarena'
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B "$root/bench.py" --java $java8 --output "$root/runs/my-equal-clock-sims" --seed 7361 --pairs-per-deck-order 2 --jobs 4 --deck-orders red/red green/green --uct-times-ms 1000 --compare-sims
```

## Společný rozpočet simulovaných voleb

Volba je předání explicitní akce simulátoru během průchodu stromem
nebo rolloutu. Samostatně se evidují větvící volby stromu, vynucené
volby stromu a volby v rolloutu. Cards počítá souvislou deklaraci
útočníků, bloků nebo odhazování jako jednu volbu. Magarena dostává
instrumentovanou kopii `MCTSAI.class` v adresáři běhu. Čítač přidává
probíhající volby před voláním `executeNextEvent`. Návštěvy přenesené
z minulého hledání samy o sobě cíl nezvyšují.

`--choice-telemetry` jen měří skutečnou práci. Osm kalibračních partií
v `uct-choice-calibration-8` dalo u Cards s 316 trajektoriemi medián
55 061 simulovaných voleb z 215 hledání. Magarena měla medián 21 186
ze všech 226 hledání a 22 542 ze 184 hledání trvajících alespoň 900 ms.
Z toho vychází společný cíl 22 500 voleb.

`--choice-budgets 22500` je cíl nové práce na jednu herní volbu.
Cards dokončí rozehranou trajektorii i při překročení cíle. Magarena
zastaví plánování dalšího rolloutu po kontrole následujícího průchodu
stromem. Zachová své předčasné ukončení, pokud najde vyřešenou výhru.
Pro Magarenu zůstává pojistka 10 sekund. Každý její logovaný search
uvádí skutečně přijatý cíl a adaptér ho kontroluje.

```powershell
$root = 'Cards/benchmark_suite/magarena'
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B "$root/bench.py" --java $java8 --output "$root/runs/my-choice-calibration" --seed 7411 --pairs-per-deck-order 2 --jobs 4 --deck-orders red/red green/green --uct-iteration-budgets 316 --choice-telemetry
& .venv/Scripts/python.exe -B "$root/bench.py" --java $java8 --output "$root/runs/my-equal-22500-choices" --seed 7441 --pairs-per-deck-order 2 --jobs 4 --choice-budgets 22500
```

| Rozpočet 22 500 | Hledání, která dosáhla cíle | Medián voleb po dosažení cíle | Medián trajektorií či aktualizací | Medián času |
|---|---:|---:|---:|---:|
| Cards | 406 z 406 | 22 592 | 103,5 trajektorie | 11,60 ms |
| Magarena | 315 z 361 | 22 578 | 122 aktualizací | 958 ms |

V potvrzeném běhu `uct-equal-22500-choices-confirmed-16` Magarena
vyhrála 11–5. Cards dosáhl cíle ve všech hledáních. Magarena skončila
44krát před cílem s vyřešenou výhrou a dvakrát dosáhla časové pojistky.
Obě pojistky nastaly v jednom zápase seedu 7443. Po vyřazení celého
jeho páru vychází skóre Magareny 10–4. První pokus s chybným předáním
limitu byl zastaven a do souhrnu se nepočítá.

V hledáních, která dosáhla cíle, utratil Cards 89,1 % voleb za rollout,
Magarena 66,1 %. Vynucené volby ve stromě tvořily 8,4 % a 29,9 %.
Automatická aplikace pravidel uvnitř jedné volby, cena kroku a distribuce
skrytých karet se mezi enginy liší. Stejný cíl tedy kalibruje počet
explicitních voleb. Výsledek šestnácti partií je měření proveditelnosti
a první odhad herní síly.

## Ablace práce ve stromu a mezi rozhodnutími

V režimu `--compare-allocation` proběhnou na každém seedu a při stejném
pořadí balíků a začínajícím hráči tři partie. Oba enginy mají stejný cíl
22 500 nových simulovaných voleb na hledání.

| Varianta | Cards | Magarena |
|---|---|---|
| Výchozí | Po první dosud nenavštívené hraně přejde v klidném bodě do rolloutu | Přenáší uložené uzly mezi rozhodnutími |
| `frontier3` | Pokračuje k třetí hraně bez předchozí návštěvy, pokud dřív nedosáhne horizontu nebo terminálu | Přenáší uložené uzly |
| `magarena-fresh` | Výchozí přechod do rolloutu | Před každým hledáním vyprázdní cache stromu |

Cards ve všech variantách používá uniformní náhodné dohrávání, osm světů
a hloubku 16. Magarena má v každém hledání svůj běžný výběr, šíření
vyřešených výsledků a jedno simulační vlákno. Vyprázdnění cache odstraňuje
i přenesené výsledky vyřešených uzlů. Počet přenesených návštěv se kontroluje
v logu každého hledání. Volby uvnitř již zahájené trajektorie mohou
překročit cíl.

```powershell
$root = 'Cards/benchmark_suite/magarena'
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
cmake --build --preset msvc-release --target cards_priority
& .venv/Scripts/python.exe -B "$root/bench.py" --java $java8 --output "$root/runs/my-uct-choice-allocation" --seed 7521 --pairs-per-deck-order 2 --jobs 4 --choice-budgets 22500 --compare-allocation
```

Běh `runs/uct-choice-allocation-7521-48` dokončil všech 48 partií.
Čtyři přiřazení červených a zelených balíků měla po dvou seedech
a oba začínající hráče. Skóre v tabulce uvádí výhry Cards a Magareny.

| Varianta | Všechny partie | Bez párů s časovou pojistkou | Cards dosáhl cíle | Magarena dosáhla cíle | Větvící strom / rollout Cards při dosažení cíle |
|---|---:|---:|---:|---:|---:|
| Výchozí | 2–14 | 1–11 | 392 / 392 | 323 / 386 | 1,73 % / 91,80 % |
| `frontier3` | 5–11 | 3–9 | 530 / 530 | 430 / 496 | 2,83 % / 86,64 % |
| `magarena-fresh` | 4–12 | 3–9 | 385 / 385 | 347 / 384 | 2,32 % / 90,07 % |

Medián mezi hledáními, která dosáhla cíle, byl ve všech ramenech
22 605–22 621 voleb u Cards a 22 583–22 609 u Magareny. Výchozí Magarena
získala návštěvy z cache ve 208 z 386 hledání. Medián byl 80 přenesených
návštěv při zásahu cache. V režimu `magarena-fresh` zaznamenala nulu
ve všech 384 hledáních. Před cílem skončila s označenou vyřešenou výhrou
63krát ve výchozí variantě, 59krát proti `frontier3` a 37krát bez cache.

V `frontier3` narazila Magarena na desetisekundovou pojistku sedmkrát
ve dvou partiích. Kontrola citlivosti vyřazuje z každého ramene obě
zahájení seedu 7521 v červeném zrcadle i seedu 7528 v zeleném zrcadle.
V ostatních párech `frontier3` obrátil tři prohry na výhry a jednu výhru
na prohru. Vypnutí cache Magareny obrátilo dvě prohry Cards na výhry.
Hry po odlišných rozhodnutích navštěvují jiné pozice, takže podíly práce
popisují pozice dosažené danou variantou. Tato série ukazuje posun
práce do větvících uzlů a signál zisku síly. Osm párů na rameno dává
příliš hrubý odhad velikosti přínosu pro změnu výchozího nastavení.

Ověření přes CTest prošlo ve čtyřech sadách
`cards_priority_test`, `cards_native_demo`, `cards_console_test`
a `cards_tactical_fixtures`. Nativní test porovnává výchozí akci a čítače,
ověřuje dosažení cíle při třech expanzích, legalitu výsledné akce a obnovu
původního stavu.
