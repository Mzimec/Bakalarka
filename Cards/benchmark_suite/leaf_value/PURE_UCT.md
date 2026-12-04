# Experimenty s učitelem UCT založeným na výsledcích partií

Všechny varianty v této sérii hrají bez neuronové sítě a ručního hodnocení
pozice. Dokončený rollout vrací výhru, remízu nebo prohru. Rollout
po 1 000 akcích dostane neutrální nulu. UCT porovnává vlastní
pozorované informace a simuluje konkrétní vzorkované světy. To zachovává
nejistotu o kartách, ale výsledek závisí na pravidlech vzorkování,
dostupných akcích a limitu simulace.

Výchozí legální menu stále slučuje opakované položení stejné země a
nabízí samostatnou aktivaci many jen u ohroženého zdroje, protože placení
probíhá také uvnitř seslání. `uct-legal` použije plné nativní menu
kromě vzdání partie. U ploché deklarace zůstává limit 64 kombinací.
`uct-staged` rozloží celou deklaraci na volby po jednotlivých bytostech
a po hledání sestaví celý plán ze statistik jednoho stromu. Náhodná
záloha vybírá mezi legálními akcemi, pokud strom k dané části nedošel.

## Varianty

| Režim | Změna proti příslušnému základu |
|---|---|
| `uct-fresh` | Jeden nový vzorek na trajektorii a společný strom. Každý vzorek má až čtyři pokusy o rekonstrukci z historie. Po vyčerpání pokusů se losuje z aktuálních omezení. |
| `uct-pool` | Původní UCT s větším poolem. `--candidate-worlds 32` je samostatná ablace proti osmi. |
| `uct-anchor-pool` | Stejný proud návrhů po dobu platnosti kotvy historie a stejné předávání pořadí jako v `uct-reuse`. Přehrání dál ověřuje novou historii. |
| `uct-anchor-reuse` | Stejný pool a navíc přenos nejvýše 16 kořenových návštěv při shodě celého multisetu světů. |
| `uct-mast` | Rollout začne uniformně. Z dokončených simulací se učí průměrnou odměnu podle typu akce a definice karty z pohledu hráče, který akci provedl. Softmax používá tyto průměry. |
| `uct-mast-frozen` | Stejná politika čte tabulku z oddělené série trénovacích her. V testu je tabulka zmrazená. |
| `uct-staged-amaf` | Postupný boj a směs hodnoty hrany s průměrem pro stejnou bojovou akci v dalších větvích. Klíč spojuje tah, hráče, typ deklarace, konkrétní bytost a cíl. Vliv sdílené hodnoty klesá s návštěvami hrany. |
| `uct-tuned` | Exploration používá UCB1-Tuned s rozptylem odměn na škále 0 až 1 a s počtem dostupností akce. |
| `uct-fpu` | Odhad dosud nenavštívené vnitřní hrany vychází z průměru rodiče. Na kořeni se dál nejdřív zkouší nepokryté akce. |
| `uct-adaptive` | Od 64 trajektorií zkouší každých 16 trajektorií oddělení odhadů na kořeni. Každá akce musí mít alespoň 16 návštěv. Interval je spouštěcí podmínka hledání, statistiky UCT jsou závislé. |
| `uct-paired` | Po zhruba třech čtvrtinách rozpočtu znovu zkouší dvě nejnavštěvovanější akce. Každá dvojice dostane stejný svět a výchozí stav obou zdrojů náhody. |
| `uct-robust`, `uct-terminal` | Dřívější varianty obnovují srovnání robustního zálohování a terminálních přechodů při shodném počtu voleb. |

## Měření v nativní aréně

Rozpočet je cíl explicitních simulovaných voleb na hledání. Trajektorie
nebo dvojice párového testu se dokončí celá, takže může cíl překročit.
Volby uvnitř souvislé deklarace nebo odhazování mají jednu pracovní
jednotku. Rekonstrukce historie a cena kroku se účtují odděleně. Aréna
hraje dvakrát stejný seed a prohodí agenty. Každá z deseti dvojic ANB
má jedenáct seedů. Limity zápasů zůstávají v logu.

Párový interval vzorkuje celé dokončené páry po dvojicích balíků. SPRT
porovnává dvě hypotézy o podílu vítězných dvojic **mezi výsledky 2–0**,
50 % a 65 %. Všechny plánované dvojice se odehrály, se samostatně
zaznamenanou první překročenou mezí. Jde o několik souběžných ablací,
proto kandidát s nejsilnějším výsledkem dostal novou sérii.

| Varianta proti `uct-uniform` | Výhry–prohry | Limity | Párový 95% interval |
|---|---:|---:|---:|
| Čerstvý svět | 108–111 | 1 | 43,6–55,5 % |
| UCB1-Tuned | 108–110 | 2 | 44,0–55,6 % |
| FPU | 113–107 | 0 | 45,0–57,7 % |
| MAST | 119–98 | 3 | 48,6–60,7 % |
| Adaptivní konec | 109–109 | 2 | 50,0–50,0 % |
| Postupný boj | 119–101 | 0 | 48,2–60,0 % |
| Párové přehodnocení | 97–121 | 2 | 38,0–50,0 % |
| Robustní zálohování | 105–113 | 2 | 46,3–50,0 % |
| Terminální režim | 109–109 | 2 | 50,0–50,0 % |
| Přenos pořadí | 109–111 | 0 | 43,2–55,5 % |
| Přenos statistik s novým vzorkováním | 109–111 | 0 | 43,2–55,5 % |

Tato série má 2 420 partií při cíli 6 000 voleb. Čerstvý vzorek dal
v průměru 44,75 světů na hledání a trval 9,29 ms proti 6,44 ms na
protistraně při souběhu osmi her. Má tedy měřitelnou cenu. Adaptivní
varianta splnila cíl v 17 507 z 17 514 hledání. Většině hledání tento
práh práci neušetřil. Párová varianta spotřebovala průměr 6 304 voleb
na hledání a častěji prohrávala. Nové losování ani párování v této
konfiguraci sílu nezvýšily.

| Další ablace při 6 000 volbách | Základ | Výhry–prohry | Další konce | Párový 95% interval |
|---|---|---:|---|---:|
| 32 světů | 8 světů | 109–110 | 1 limit | 43,6–55,5 % |
| Plné nativní menu | Výchozí UCT | 114–104 | 1 remíza, 1 limit | 46,1–58,0 % |
| Postupný boj s AMAF | Postupný boj | **135–84** | 1 limit | **56,4–67,4 %** |
| Stejné návrhy z kotvy historie | Přenos pořadí | 107–113 | 0 | 43,2–54,1 % |
| Kotva a přenos statistik | Přenos pořadí | 100–120 | 0 | 40,0–50,9 % |
| Přenos statistik při stejném poolu | Stejný pool bez statistik | 112–108 | 0 | 47,3–54,5 % |
| Zmrazená MAST tabulka | Online MAST | 113–106 | 1 limit | 46,3–57,3 % |

Stabilní pool v přímé ablaci umožnil importovat 6 166 návštěv v 441 z
16 459 hledání. Přínos v herní síle zůstává otevřený. Trénink zmrazené
MAST tabulky použil 60 zápasů na jiných seedech. Zaznamenal 31 165 146
výskytů akcí z dokončených rolloutů do 622 použitých položek.
Na testovacích seedech měl výsledek blízko online režimu.

Postupný boj s AMAF potvrdil přínos proti postupnému boji i při cíli
22 500 voleb na nových seedech. Vyhrál **128–91** s jedním limitem
a párovým intervalem **53,7–63,8 %**. SPRT překročil mez pro p65 v
prvním bloku po 80 párech. Čas byl 40,05 ms na hledání proti 38,30 ms
v této aréně se sedmi souběžnými zápasy a běžícím externím pilotem.

## Příkazy

Z kořene repozitáře. Každý běh potřebuje nový výstupní adresář.

```powershell
cmake --build --preset msvc-release --target cards_priority
$bench = 'Cards/benchmark_suite/leaf_value/bench.py'
$runs = 'Cards/benchmark_suite/leaf_value/runs'
$base = @('--worlds','8','--depth','16','--iterations','4096','--choice-budget','6000','--jobs','8','--sprt')
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 52610003 --baseline uct-uniform --variants uct-fresh uct-tuned uct-fpu uct-mast uct-adaptive uct-staged uct-paired uct-robust uct-terminal uct-reuse uct-reuse-stats --output "$runs/my-pure-uct"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 52610003 --baseline uct-uniform --variants uct-pool --candidate-worlds 32 --output "$runs/my-pool32"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 52610003 --baseline uct-staged --variants uct-staged-amaf --output "$runs/my-amaf"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 52610003 --baseline uct-anchor-pool --variants uct-anchor-reuse --output "$runs/my-reuse"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 3 --seed 52810003 --baseline uct-uniform --variants uct-mast --collect-mast --output "$runs/my-mast-train"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 52610003 --baseline uct-mast --variants uct-mast-frozen --mast-table "$runs/my-mast-train/mast-table.json" --output "$runs/my-mast-frozen"
& .venv/Scripts/python.exe -B $bench matches --worlds 8 --depth 16 --iterations 4096 --choice-budget 22500 --jobs 7 --sprt --seeds 11 --seed 53310003 --baseline uct-staged --variants uct-staged-amaf --output "$runs/my-amaf-confirm"
```

Soubory `matches.jsonl` uchovávají výsledky po kombinacích balíků
a seedech. `matches-summary.json` uvádí původ nativní knihovny,
skutečný počet voleb, počet trajektorií a odhad nákladů. Trénink MAST
vytváří navíc `mast-table.json` v adresáři běhu.

## Vyšší rozpočet proti výchozímu UCT

Při cíli 22 500 voleb na stejných nových seedech porazil postupný boj
s AMAF výchozí UCT **117–101**, se dvěma limity a párovým intervalem
48,1–58,3 %. Výsledek proti základu má širší nejistotu než přímá ablace
AMAF proti stejnému typu deklarace. Online MAST v této sérii prohrál
**97–123**, s párovým intervalem 38,6–49,5 %. Jeho zisk z menšího
rozpočtu se při vyšším rozpočtu nepotvrdil.

| ANB balíky | AMAF proti postupnému boji | AMAF proti výchozímu UCT |
|---|---:|---:|
| white/blue | 15–7 | 11–11 |
| white/black | 14–7 | 11–9 |
| white/red | 17–5 | 15–7 |
| white/green | 13–9 | 10–12 |
| blue/black | 11–11 | 11–11 |
| blue/red | 15–7 | 13–9 |
| blue/green | 11–11 | 9–13 |
| black/red | 12–10 | 13–9 |
| black/green | 11–11 | 9–13 |
| red/green | 13–9 | 15–7 |

## Pilot proti Magareně

V každém rameni se odehrály čtyři páry při 6 000 simulovaných volbách.
Varianty, které vyžadují navazující nativní historii, a MAST se zmrazenými
parametry se testovaly v nativní aréně. Adaptér Magareny každé rozhodnutí
sestaví z nového snapshotu a historii ani trénovací tabulku nepředává.

| Varianta Cards | Výhry Cards – výhry Magareny |
|---|---:|
| Výchozí UCT | 3–5 |
| Čerstvý svět | 2–6 |
| UCB1-Tuned | 3–5 |
| FPU | 2–6 |
| Online MAST | 1–7 |
| Adaptivní konec | 2–6 |
| Postupný boj | 3–5 |
| Párové přehodnocení | 1–7 |
| Robustní zálohování | 3–5 |
| Terminální režim | 0–8 |
| Plné nativní menu | 1–7 |
| Postupný boj s AMAF | 2–6 |

Osm partií v jednom srovnání stačí k ověření měřicí cesty,
výkonnostní pořadí vyžaduje více seedů. V tomto pilotu padla pojistka
deseti sekund ve dvou partiích v ramenech `uct-fresh` a `uct-tuned`.
Při vyřazení dotčeného páru z příslušného ramene mají výsledky 0–6
a 3–3. Ostatní předčasná ukončení Magareny v pilotu označila vyřešenou výhru.

```powershell
$mag = 'Cards/benchmark_suite/magarena'
$java8 = 'C:/Program Files/Java/jre1.8.0_503/bin/java.exe'
& .venv/Scripts/python.exe -B "$mag/bench.py" --java $java8 --output "$mag/runs/my-pure-uct-mag-pilot" --seed 7801 --pairs-per-deck-order 1 --jobs 5 --choice-budgets 6000 --uct-style uct-uniform uct-fresh uct-tuned uct-fpu uct-mast uct-adaptive uct-staged uct-paired uct-robust uct-terminal uct-legal uct-staged-amaf
& .venv/Scripts/python.exe -B "$mag/bench.py" --java $java8 --output "$mag/runs/my-pure-uct-amaf-mag-confirm" --seed 8041 --pairs-per-deck-order 26 --jobs 6 --choice-budgets 6000 --uct-style uct-staged-amaf --sprt
```

Hlavní výstupy mají odstavec s rozpočty a otisky knihoven. V externí
aréně zůstávají jednotlivá rozhodnutí a počty práce v `games.jsonl`
a v podadresářích s logy obou agentů.

## Přesný důkaz a úplné menu při použití AMAF

`uct-solved` zkouší omezený minimax při veřejně známých rukou a prázdných
knihovnách. Dokáže šířit dokazatelný výsledek přes reakce a řešení zásobníku.
Rozpracovaná větev s náhodou, neveřejnou navazující volbou nebo vyčerpaným
limitem zůstává otevřená. Důkaz používá nejvýše pět kroků do hloubky
a 96 aplikací akcí. Zaúčtuje provedenou práci do rozpočtu. V nativním
testu prokázal smrtící Shock přes průchod prioritou. V aréně při 6 000
volbách proti `uct-legal` obě strany vyhrály 110 partií a gate
veřejného důkazu se v žádném hledání neotevřela.

`uct-staged-amaf-legal` kombinuje postupný boj s AMAF a plným nativním
menem. Proti původnímu AMAF při stejném rozpočtu vyšel **108–112**
s intervalem 42,7–55,5 %. Tento vzorek ponechává prostor pro rozdíl
v obou směrech. Je to dostupná varianta s akcemi přímo z pravidel,
statistickým pořadím v boji a uniformním rolloutem.

```powershell
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 53310003 --baseline uct-legal --variants uct-solved --output "$runs/my-solved"
& .venv/Scripts/python.exe -B $bench matches @base --seeds 11 --seed 53310003 --baseline uct-staged-amaf --variants uct-staged-amaf-legal --output "$runs/my-amaf-legal"
```

## Čerstvé světy a adaptivní rozpočet při 22 500 volbách

| Varianta proti výchozímu UCT | Výhry–prohry | Párový 95% interval | Průměr skutečných voleb na hledání |
|---|---:|---:|---:|
| Čerstvý svět na trajektorii | 109–111 | 43,6–55,5 % | 22 625,5 proti 22 637,3 |
| Adaptivní konec | 110–110 | 50,0–50,0 % | 22 628,9 proti 22 638,9 |

Čerstvý režim přijal 2 284 225 vzorků v 12 541 hledáních. Na hledání
udělal průměrně přibližně **669 posunů v rekonstrukci historie** proti
**30** u standardního poolu. Do hlavního rozpočtu se započítává samotný
strom a rollout. Rekonstrukce je evidovaná zvlášť, takže shoda základního
rozpočtu tuto režii neskrývá. Při adaptivním konci se průměr ušetřených
voleb pohyboval kolem deseti. V této sérii má log časový skok přibližně
37 minut, proto se vyhodnocují výsledky a čítače práce.

```powershell
& .venv/Scripts/python.exe -B $bench matches --worlds 8 --depth 16 --iterations 4096 --choice-budget 22500 --jobs 7 --sprt --seeds 11 --seed 53310003 --baseline uct-uniform --variants uct-fresh uct-adaptive --output "$runs/my-fresh-adaptive-confirm"
```

## Potvrzení AMAF proti Magareně

V novém běhu `uct-amaf-6000-confirm-208` se dohrálo všech 104 párů.
Cards s AMAF získal **80–128**, tedy **38,5 %** a párový interval
**32,2–44,7 %**. Mezi výsledky 2–0 získal 16 proti 40, první hranice
SPRT padla pro p50 po 20 párech. V tomto testu byla Magarena při daném
cíli práce silnější.

| Balík Cards / balík Magareny | Výhry Cards – výhry Magareny |
|---|---:|
| red/red | 20–32 |
| red/green | 29–23 |
| green/red | 12–40 |
| green/green | 19–33 |

Cards dosáhl cíle ve všech 6 235 hledáních. Magarena jej dosáhla v
5 124 z 5 406 hledání. Medián v této skupině byl 6 098 voleb u Cards
a 6 081 u Magareny. Dalších 278 hledání Magareny skončilo s vyřešenou
výhrou a čtyři narazila na časovou pojistku. Vyřazení celých čtyř
dotčených párů dává **76–124**. Log tohoto běhu má stejně jako souběžná
nativní série časový skok přibližně 37 minut. Časové údaje z něj se
nepoužívají k porovnání rychlosti.

Toto potvrzení měří AMAF proti Magareně. Párovou sílu samotné změny
v bojové politice ukazuje nativní přímá ablace AMAF proti postupnému
boji. Ostatní portovatelné varianty mají proti Magareně pilotní velikost.

Doplňkový pilot při stejných 6 000 volbách přidal osm partií pro každou
ze tří variant. `uct-solved` skončil 2–6, úplný AMAF 3–5 a výchozí UCT
s 32 světy 1–7. Výsledky jsou v `pure-uct-legal-solver-pilot-16` a
`pure-uct-pool32-pilot-8`. Tyto počty slouží k ověření zápasové cesty.

```powershell
& .venv/Scripts/python.exe -B "$mag/bench.py" --java $java8 --output "$mag/runs/my-legal-solver-pilot" --seed 7801 --pairs-per-deck-order 1 --jobs 3 --choice-budgets 6000 --uct-style uct-solved uct-staged-amaf-legal
& .venv/Scripts/python.exe -B "$mag/bench.py" --java $java8 --output "$mag/runs/my-32-world-pilot" --seed 7801 --pairs-per-deck-order 1 --jobs 3 --choice-budgets 6000 --worlds 32
```

Ověření přes CTest pokrývá nativní search, konzoli, nativní demo a
taktické kontroly. Kontrolní pozice ověřují nové světy po 64. trajektorii,
hotové deklarace útoku i bloku z jediného rozpočtu a přesný důkaz
včetně odmítnutí skrytého stavu.
