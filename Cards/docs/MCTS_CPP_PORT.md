# Port Cards do C++

Větev `main` používá nativní simulátor, IS-MCTS, PIMC a konzoli
`cards_native`. Python engine slouží jako reference pro pravidla. C++ modul
má číslované binární rozhraní ve verzi 36.

Rozložení zdrojů popisuje [mapa složek C++ enginu](../native/README.md).

Pro všechny Pythonové příkazy nejdřív nastav `$cardsReference` a `PYTHONPATH`
podle [návodu k oddělené referenci](PROJECT_STRUCTURE.md#python-reference).

## Co běží v C++

| Oblast | Pokrytí |
| --- | --- |
| Karty | Všech 91 karet z Python katalogů starter a control a tři definice tokenů mají nativní definici v [card_rules.hpp](../native/rules/card_rules.hpp). |
| Začátek partie | Validace dvou balíčků, volba začínajícího hráče, zamíchání ze seedu, úvodní ruce a London mulligan včetně pořadí karet na spodku knihovny. |
| Priorita | Pass, vzdání, vyložení země, vícebarevné placení, manové schopnosti bytostí a více aktivací na zdroj. Ceny pokrývají tapnutí, odhoz a oběť. K dispozici jsou slevy, omezení cíle a samostatná vazba dvou cílů. |
| Stůl | Bytosti, enchantmenty, aury, tokeny a žetony +1/+1. Dočasné efekty mění sílu, odolnost i klíčová slova. Průběžná pravidla podle životů, počtu zemí, podtypu a klíčového slova mění statistiky nebo cenu. Aury mohou přidat klíčové slovo, trigger nebo omezení odtapnutí či boje. |
| Boj | Útočníci, blokující, více blokujících proti jedné bytosti, současné vyhodnocení zranění, létání, dosah, vigilance, spěch, double strike, deathtouch, trample, lifelink a omezení Pacifismu. Kočky Leonin Warleadera vstupují tapnuté a útočící. |
| Události | Triggery mohou reagovat na vstup a úmrtí bytosti, útok, zablokování, zranění v boji, seslání kouzla, zisk životů a fáze tahu. Aktivní hráč položí svou skupinu první a soupeř druhou. U každé skupiny se volí pořadí a cíle. |
| Efekty | Společné operace řeší jednotlivé i hromadné účinky. Vyhodnocení může čekat na scry, přijetí volitelného triggeru, odhoz nebo obětování. Lízání, mill a přesuny mezi zónami pracují se stejným ID karty. |
| Kolo | Priorita v jednotlivých krocích, vyprázdnění zásoby many, pořadí a lízání z knihoven, odhoz do limitu ruky, přechod tahu, odtapnutí a odstranění zranění. |
| Search | Nativní IS-MCTS se sdíleným stromem a nativní PIMC s oddělenými stromy. Oba podporují UCT, PUCT s uniformními priory a materiálové hodnocení. Samostatně je dostupný původní UCT nad jednou pozicí. |

## Nativní vyhledávání

Konzolový hráč při hře volá `cards_priority_information_search`. Rozpočet
128 iterací se ve výchozím nastavení dělí mezi čtyři vzorkované světy. Předpokladem
jsou oba známé seznamy balíků. Vzorkovač bere množinu zbývajících definic,
počty karet a pozorované skutečnosti. Vlastní ruka a veřejně známé karty
zůstávají ve stejných slotech. Obsah neznámé části soupeřovy ruky a
neznámé pořadí obou knihoven se losují bez vracení z jejich příslušných
množin. Seed search je oddělený od skutečného rozdání.

Konzole zaznamenává karty veřejně vrácené do ruky a u každého hráče jeho
vlastní znalost vršku a spodku knihovny po scry nebo mulliganu. Ukládají
se jen okraje, které jsou hráči stále známé. Při rozhodování si hráč bere
svou část těchto faktů. Konzole i nativní turnaj navíc aktualizují
samostatnou paměť po každé skutečné akci, včetně vynucených akcí.

### Historie skutečné hry v IS-MCTS

Informační klíč navazuje na průběžný otisk veřejné historie a vlastní
paměti rozhodujícího hráče. Pro vzorkování si hra drží jednu výchozí
pozici z otevřeného okna priority a nejvýše šest následujících akcí.
Z výchozí pozice se před replayem znovu vzorkují neznámé karty a použije
se samostatný seed. Replay provede vlastní zaznamenané akce a ověří
dostupnost veřejně oznámených akcí soupeře. Soukromé volby soupeře se
odvozují z legálních možností ve vzorku pomocí heuristiky s 20% podílem
rovnoměrné volby. Po každé akci se porovnají veřejná fakta a vlastní
pozorování. Do stromu se přijme svět, který navíc odpovídá aktuálnímu
informačnímu klíči a nabídce akcí u kořene.

Při cíli čtyř světů může nastat nejvýše 16 pokusů o replay a 96
pravidlových posunů. Pokud projde jeden až tři světy, search rozdělí
stejný počet trajektorií mezi ně. Vzorkování z aktuální pozice se použije
při nulovém počtu ověřených světů nebo při chybějícím úseku. Replay
nezačíná během mulliganu a úsek končí před otevřeným replacement
rozhodnutím.

Vlastní pozorované líznutí může už při vzorkování určit příslušnou
pozici v knihovně. Podmínka platí pro úvodní posloupnost passů s
doloženým pravidlovým chováním knihovny a pro běžná líznutí v draw stepu
bez replacement pravidel. Zbytek neznámých karet se zamíchá podmíněně
a celý replay stále ověřuje pozorování i nabídku u kořene. Tato evidence
je součástí návrhu vzorku. Pozorovatel v simulaci získá znalost líznuté
karty při odpovídajícím kroku.

Ve výsledku search a turnajovém JSONL jsou `history_attempts`,
`history_advances` a `history_worlds`. `history_candidates` uvádí
počet ověřených světů před rozhodnutím o použití sady a `history_draws`
počet vlastních líznutí použitých jako podmínka vzorku. Posuny replaye
se vykazují zvlášť od posunů při prohledávání.

### Měření variant historie

102 kořenů po rozdání ze čtyř dokončených partií Green IS-MCTS proti
Blue PIMC. Seedy 13 a 29 s oběma startujícími hráči, heuristic PUCT,
128 iterací, cíl 4 světů a depth 8. Hry vedla varianta s replayem
vyžadujícím plnou sadu. Všech pět variant dostalo na každém kořeni
stejnou pozici, aktuální znalosti a seed. Dvě měření v samostatných
procesech, v každém deset vzorků na variantu a kořen se střídáním
pořadí. Tabulka uvádí součet mediánů jednotlivých kořenů v rámci
procesu. Čas zahrnuje přípravu světů a strom. Zápis po skutečné akci
proběhl mimo měřený interval.

| Varianta | Čas v obou měřeních, ms | Pokusy | Plná sada | Menší sada | Fallback po pokusech |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vzorkování z aktuální pozice | 168,12 / 166,56 | 0 | — | — | — |
| Replay s požadavkem na čtyři světy | 178,05 / 175,88 | 575 | 88 | 0 | 11 |
| Replay s přijetím menší sady | 176,09 / 175,42 | 575 | 88 | 6 | 5 |
| Replay s podmíněním líznutí | 172,73 / 171,85 | 432 | 96 | 0 | 3 |
| Obě změny | 172,95 / 171,26 | 432 | 96 | 2 | 1 |

Ve třech kořenech během boje chyběl úsek vhodný k replayi. Na 15
kořenech s doloženým líznutím klesl počet pokusů z 203 na 60 a všech
15 získalo čtyři světy. Každé hledání dokončilo 128 trajektorií a
všech pět variant doporučilo na všech 102 kořenech stejnou akci.
Pro reprodukci těchto variant přes C API použij `history = nullptr`
pro aktuální pozici nebo `history_options` s bity `use_partial_history`
a `condition_history_draws` samostatně i dohromady. Nulové volby při
napojené historii vyžadují všechny čtyři světy.

Stejné porovnání na 81 kořenech ze čtyř partií Blue IS-MCTS proti
Red PIMC proběhlo jednou. Součty mediánů v pořadí tabulky byly
119,15 / 128,93 / 129,43 / 126,33 / 127,28 ms. Fallback po pokusech
klesl z 15 na 7 a nová varianta použila tři menší sady. Na 20 kořenech
s doloženým líznutím klesl počet pokusů z 211 na 80 a všechny získaly
čtyři světy. Doporučené akce se shodovaly i v této dvojici balíků.

Informační uzel používá veřejné události a stav, identitu rozhodujícího
hráče a jeho soukromou historii, včetně známé části vlastní knihovny.
Informace o neznámých kartách vstupují do simulovaných pravidel. Nabídky
se překládají na stejné akce pomocí veřejných adres a identit soukromých
karet podle definice. Cizí soukromá historie se při tvorbě uzlu
nepřidává. Soukromé volby uvnitř scry a odhozu vstupují do paměti
hráče, který je provádí. Stav se čte přímo z plochých polí.

Strom ukládá uzly a statistiky hran do dvou souvislých polí. Vybírá
z akcí legálních v právě simulovaném světě. Kořen doporučuje akci
s nejvíce návštěvami a při shodě s vyšší průměrnou hodnotou. Výstup
vykazuje i počet uzlů navštívených ve více světech, zvlášť mimo kořen.
Jednoznačné posuny uvnitř trajektorie probíhají přímo. U passů, které
změní jen prioritu, fázi nebo vyprázdní manu, se průběh zaznamená a
úplný pohled se sestaví až při další volbě nebo skutečné změně stavu.

V PIMC má každý svět vlastní strom. Kořenová akce dostane průměrnou
hodnotu pouze tehdy, když byla navštívena ve všech vzorcích. PIMC
obsluhuje také přípravu hry včetně mulliganu. V kandidátech se
slučují identická vyložení základní země. Manu při placení kouzel a cen
řeší nativní plánovač. Samostatné nabídky manuálních manových akcí a vzdání
jsou dostupné při živém hraní. Hodnocení listu zahrnuje životy, ruku, manu,
stůl, sílu, odolnost a dostupné schopnosti. Uvnitř rozpracovaného stacku a
boje se search může prodloužit o osm rozhodnutí.

## Jak přibývají schopnosti

Definice karty obsahuje seznam triggerů. Položka spojuje druh události,
podmínku, požadovanou vazbu na událost a operaci s parametry. Zápis na
stack rozlišuje zdroj, jeho inkarnaci a index schopnosti v definici.
Pokud operace potřebuje obránce nebo vstupující bytost, uloží se také její
ID a u bytosti inkarnace. Údaje se zachytí ve chvíli události.

Stejné filtry skupin řídí ničení, zranění, tapnutí i přidávání žetonů.
Wall of Runes, Opt a Octoprophet sdílejí volbu pro scry. Opt po ní
pokračuje v sekvenci operací kouzla. Bad Deal na stejném principu pokračuje
po odhozu soupeře. Skeleton Archer a Riddlemaster Sphinx používají stejná
pravidla výběru a kontroly cíle jako kouzla. Sphinx navíc při vyhodnocení
nabídne volbu, zda účinek provést.

Hromadná smrt zachytí triggery proti témuž stolu před prvním přesunem
bytosti. Eternal Thirst tak zachová trigger původního nositele i po
současném zániku tokenu a znovupoužití jeho slotu rozliší inkarnace.
Sengir Vampire má po dobu tahu dostupný bitset živých inkarnací, kterým
způsobil zranění. Při odchodu zdroje či cíle ze stolu se příslušné bity
odstraní, po konci tahu se historie vyčistí.

Konzolový program odehraje partii od založení po konec bez Pythonu.
Použije dva vestavěné seznamy o 60 kartách nebo načte vlastní textové seznamy.
Karty chybějící v nativním katalogu vyvolají chybu při načítání. Výsledek
ztráty hry zahrnuje také neúspěšné líznutí a vzdání.

## Reprezentace

- Statický katalog obsahuje cenu, typ efektu, typ cíle a základní statistiky.
  V konkrétní hře odkazují karty na katalog přes neměnné ID.
- Společná kapacita je 256 slotů pro karty a tokeny. Stav se rozměřuje
  podle počtu karet a schopností přítomných v balících. Podmíněná pole
  drží například druhý cíl na stacku, dočasnou odolnost nebo historii
  zranění. Historie má jeden řádek na zdroj, který ji používá, a jeden
  bit na možný cíl. Binární výměnný formát má pevnou kapacitu.
  Slot tokenu lze použít znovu s novou inkarnací. Pokud stále zůstává
  odkaz z právě blokující bytosti, slot se uvolní k opětovnému použití
  až po skončení boje nebo odchodu posledního blokujícího.
  Překročení kapacity vrátí aktuální akci zpět.
- Skupiny zón a tapnutí jsou 32bitové masky. Mana a cíle procházejí
  relevantní bity. Stack nese zabalené ID karty, cíle a schopnosti plus
  inkarnace cílů a zdroje i případná data události. Při vyhodnocení se
  znovu ověřuje platnost a inkarnace cílené karty. Knihovna má ID vrchní
  a spodní karty a odkazy mezi ID v plochém poli. Scry upravuje vazby
  mezi prohlédnutými kartami a jejich napojení na zbytek knihovny.
- Undo záznam o velikosti osmi bajtů ukládá index a původní hodnotu pole.
  Trajektorie se vrací ke značce a uloženému klíči. Kopie pozice při
  trajektorii nevzniká.
- Zobristův klíč se aktualizuje pomocí XOR při změně pole a zahrnuje
  i pořadí knihovny a pozici v generátoru náhody. Je to klíč plného
  stavu. UCT spojuje uzly přes konkrétní posloupnosti akcí.
- Strom má souvislé pole uzlů a hran. Hrana má 64bitový kód akce
  a číselné ID potomka. Hrana nadále zabírá nejvýše 24 B. Uzly si
  drží rozsahy hran.
- Rozpracované volby v boji, cleanupu a mulliganu se skládají po ID.
  Čekající triggery tvoří seřazené ploché záznamy. Opakované spuštění se
  počítá samostatně a stejné záznamy sdílí jednu volbu v nabídce. Před
  udělením priority se záznamy podle volby hráče přesunou na stack.
  Přerušené vyhodnocení kouzla drží ID kouzla a číslo další
  operace. Rozpracovaná volba je součástí hashe a undo logu.
  Nativní UCT počítá každou dílčí volbu jako posun hloubky.

## Ověření

Nativní test IS-MCTS porovnává volbu, hodnotu i práci při pozměněném
skutečném obsahu skryté ruky, pořadí knihovny a seedu rozdání. Ověřuje
sdílení mimo kořen, uzly soupeře, scry a zachování původního stavu.
V Release doběhlo 24 celých partií v IS-MCTS se střídáním UCT a PUCT,
starter balíky i Azoriusem. Ve všech se sesílala kouzla a útočilo.

### Čas nativního IS-MCTS a PIMC

Dva kořeny z partie zeleného proti černému starter balíku se seedem
2026. První hráč začíná a oba ponechají úvodní ruku. Pro zachycení
kořenů se přednostně hrají země, pak kouzla a útočí se. Cílené
kouzlo upřednostňuje soupeře. Od pátého tahu se bere první nabídka
deklarace útoku a první hlavní fáze se čtyřmi nebo více legálními
akcemi včetně seslání. Oba režimy se měřily na stejných pozicích
v Release přes C rozhraní. Rozpočet byl 128 trajektorií, čtyři světy,
hloubka 8, až osm kroků na vyřešení rozpracovaného stavu, UCT a seed
vzorkování 31. Jde o mediány sta opakování po zahřátí se střídáním
pořadí režimů.

| Pozice | PIMC čas / posuny | IS-MCTS čas / posuny | Sdílené uzly pod kořenem |
| --- | ---: | ---: | ---: |
| Útok, tah 5 | 0,167 ms / 888 | 0,780 ms / 1 014 | 0 |
| Priorita, tah 10 | 0,294 ms / 468 | 1,058 ms / 895 | 8 |

V obou pozicích se vybrala stejná akce. Před odkladem projekce po
prostém passu byly mediány nativního IS-MCTS 1,785 a 1,865 ms při
stejném počtu posunů, sdílených uzlů a stejné volbě. Rozdílné počty
posunů PIMC a IS-MCTS patří k odlišným stromům a průchodům. Tyto dva
kořeny neporovnávají rychlost s produkčním Pythonem ani kvalitu hry.

### C++ a Python ze stejné pozice

`native/tools/compare/search_comparison.py` zachytí tři pozice ze společné partie Green
vs. Black (seed 2026). Sdílené rozdání, stav a legální akce se ověřují
diferenciálně. Ze všech tří kořenů prošlo po osmi dalších hranách
stejné skriptované pokračování, včetně kontroly pozice a menu. Doporučení
searchů se při této kontrole nevykonávají.

Obě varianty jsou IS-MCTS s UCT, 128 trajektoriemi celkem, čtyřmi
vzorkovanými světy, hloubkou 8 a až osmi kroky na ustálení. Obě dostanou
seznamy balíků a kořen bez evidence z dřívějších rozhodnutí. Seed searchu
je 31. Samplery a způsob vybírání světa pro trajektorii jsou vlastní
každému enginu. Python používá aktuální pozici, reuse světa, osm checkpointů
s admission `resumed` a kompresi vynucených akcí.

Časy jsou mediány tří čerstvých Pythonových searchů a 101 nativních
searchů v Release po prvním nativním zahřátí. Časy zahrnují přípravu
vzorkovaných světů a celý search z připraveného kořene. Příprava živého
Pythonového rozhodnutí a zachycení kořene probíhají před tímto intervalem.
Všechny běhy dokončily 128 trajektorií bez fallbacku.

| Kořen | C++ wall | Python `horizon` wall | Python `first_leaf` wall | Stejná vybraná akce |
| --- | ---: | ---: | ---: | --- |
| 83, priorita v tahu 5 | 1,296 ms | 6,374 s | 6,732 s | Zahrát Forest #46 |
| 91, útok v tahu 5 | 0,785 ms | 1,108 s | 1,265 s | Zaútočit Jungle Delverem #2 |
| 202, priorita v tahu 10 | 1,060 ms | 10,445 s | 12,539 s | Seslat Mardu Outridera #70, odhodit Vampire Opportunista #67 |

| Kořen | Legální akce | Akce searchu C++ / Python | Posuny C++ / Python `horizon` / `first_leaf` | Uzly C++ / Python `horizon` / `first_leaf` |
| --- | ---: | ---: | ---: | ---: |
| 83 | 4 | 2 / 4 | 1 217 / 1 390 / 1 276 | 5 / 11 / 11 |
| 91 | 2 | 2 / 2 | 1 014 / 1 024 / 1 015 | 1 / 1 / 1 |
| 202 | 9 | 9 / 9 | 895 / 1 086 / 939 | 9 / 9 / 9 |

Posuny v Pythonu jsou logické a zahrnují i zásahy transition cache.
V režimu `horizon` bylo z uvedených součtů 383, 64 a 432 nových
volání simulátoru. Režim `first_leaf` provedl 346, 64 a 399 nových volání.
Průměrná hodnota kořenové akce se odvíjí od evaluátoru každého enginu.

V kořeni 83 rozděluje C++ návštěvy mezi pass a jednoho Forest zástupce
40 : 88, Python 17 : 111 po součtu všech tří Forestů. Obě varianty v
kořeni 91 mají 63 návštěv neútočení a 65 návštěv útoku, ale liší se
posuny a hodnoty. Ve třetím kořeni mají oba searche devět uzlů a stejnou
volbu včetně odhozené karty, jednotlivé počty návštěv se mírně liší.
Rozdíly v průběhu zahrnují výběr soupeřovy akce, načasování listu,
vzorkování a sloučení identických zemí. Naměřený poměr času zahrnuje celý
tento rozdíl v algoritmu a reprezentaci.

Reprodukce z kořene pracovní kopie větve:

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path Cards)"
$env:PYTHONHASHSEED='0'
python -B Cards/native/tools/compare/search_comparison.py Cards/artifacts/cpp-priority-build/Release/cards_priority.dll
```

### Celá partie s IS-MCTS na obou stranách

Green a Black starter, seed 2026, začíná zelený. Založení partie prošlo
diferenciální kontrolou se sdíleným generátorem rozdání. Oba hráči v
obou bězích ponechali první sedmikaretní ruku. Každý engine řídil obě
strany vlastním IS-MCTS s UCT, 128 trajektoriemi na search, čtyřmi světy,
hloubkou 8 a rozpočtem osmi kroků na ustálení. Python použil `horizon`
a stejná nastavení obnovy světa jako v porovnání jednotlivých kořenů.

| Běh | Čas celé partie | Požadavky | Searche | Dokončené trajektorie | Posuny | Výsledek |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| C++ Release, medián 11 běhů | 50,498 ms | 250 | 38 | 4 864 | 38 756 | Green, tah 11 |
| Python, jeden běh | 234,440 s | 262 | 37 | 4 736 | 41 367 | Green, tah 11 |

Python využil 232,938 s procesového CPU. Součet samostatných intervalů
searchu byl 225,129 s wall a průchod skončil bez fallbacku. C++ bylo v
této dvojici partií přibližně 4 643× rychlejší. Počty požadavků odrážejí
i rozdílnou granularitu rozhodnutí, zejména v boji. Posuny Pythonu jsou
logické a zahrnují zásahy transition cache.

První rozdíl v porovnané posloupnosti prioritních akcí mimo pass byl
u čtrnácté akce. C++ aktivovalo Jungle Delvera v upkeepu devátého tahu.
Python jako svou čtrnáctou akci zahrál Forest v hlavní fázi téhož tahu.
Poměr zahrnuje průchod konkrétními partiemi, včetně toho, jaké pozice
si obě varianty vybraly a analyzovaly. Nativní čas pochází z běhů bez
pozorovatele. Posloupnost akcí kontroluje samostatný nativní průchod.
Python zaznamenává vybrané akce a čítače v paměti.

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path Cards)"
$env:PYTHONHASHSEED='0'
python -B Cards/native/tools/compare/match_comparison.py Cards/artifacts/cpp-priority-build/Release/cards_priority.dll
```

Diferenciální kontrola herního běhu prochází 5&nbsp;391 hran ve 120 scénářích.
Pokrývá všechny nabídky a větve krátkých prioritních oken a vybrané průchody
přes kola a boj. Na každé hraně srovná pole exportované pozice a legální
nabídku s Python enginem. Nativní dílčí volby boje a odhozu odvozuje z
úplných možností Pythonu. Přepočítá klíč, po undo ověří původní bajty a klíč
a zkusí znovu importovat rozpracované volby, obsazený stack a stavy
s přidanými nebo zaniklými tokeny.

Případy zahrnují 120 karet v pozici, 84 rozhodnutí až do prohry při líznutí,
všechny způsoby rozdělení čtyř bodů zranění mezi tři blokující,
odstranění útočníka nebo blokující bytosti před zraněním, dva odhozy
v cleanupu, vyprázdnění zásoby many na konci kroku a Counterspell proti kouzlu.
Nativní test pokrývá slot 255,
vliv pořadí knihovny na klíč a zachování triggeru Spiritual Guardian
po odstranění jeho zdroje. Nové scénáře zahrnují změnu odolnosti po poklesu
životů, reakci na aktivovanou schopnost, několik současných triggerů, obě
volby Optu, prohru při líznutí z prázdné knihovny a trample s přítomným
i odstraněným blokujícím. Součástí kontroly je také vrácení očarované
bytosti do ruky, ztráta cíle Cruel Cutu po zvýšení jeho síly, zachování
Inescapable Blaze po Counterspellu a vyhodnocení schopnosti Vampire
Opportunist po opuštění stolu. Cloudkin Seer líže přes trigger až při jeho
vyhodnocení.

Kontroly tokenů zahrnují dva vstupní triggery ze stejného Oratora, odchod
a opětovné obsazení slotu, zachování původního cíle starého kouzla, návrat
po překročení kapacity a blokování létajícího útočníka nově vytvořenými
Spirity. Dvě kočky s Angel of Vitality přidají čtyři životy a spustí dva
triggery Hallowed Priesta, případně včetně jeho původní inkarnace, když
ve stejném boji zemře. Při portu se opravila také Python aktivace
Sanitarium Skeletonu, která teď používá inkarnaci ze hřbitova.

Nové scénáře porovnávají oba triggery Siege Dragona, odstranění Wallu
v odpovědi na trigger, scry ze schopnosti, více útoků spouštějících Raid
Bombardment a bonus Ogre Battledriveru při změně zóny vstupující bytosti.
Kontrola Moorland Inquisitora ověřuje i rozdíl mezi získáním first
strike před prvním zraněním a po něm. Nativní test dvou čekajících
schopností z jednoho zdroje ověřuje obě pořadí, import i undo.

CTest prošel v Release i Debug ve všech čtyřech cílech. Pythonové sady
`test_starter_cards.py` a `test_five_starters_ai.py` prošly ve 114 případech s balíkem
`game.ai.experiments` načteným z hlavní pracovní kopie. Git tento balík
ignoruje a samostatná pracovní kopie větve ho postrádá. Bez něj selžou
dva turnajové testy při importu.

Kontrola založení hry porovnala dalších 26 rozhodnutí od volby začínajícího
hráče po první upkeep. Ověřila sedmikaretní ruce ze dvou balíčků o 60
kartách, opakovaný mulligan obou hráčů, pořadí spodních karet, prázdnou
úvodní ruku i limit mulliganů. Python v tomto testu dostává stejný přenosný
generátor náhody jako C++. Jeho běžný generátor zůstává samostatný, takže
stejný seed v obou aplikacích sám o sobě neslibuje shodné rozdání.
Šest celých partií se všemi pěti starter balíky a `azorius_stage1.txt`
porovnalo dalších 2&nbsp;758 hráčských voleb, včetně 109 seslání a 80
deklarací jednotlivých útočníků. Při každé volbě se porovnává pozice a
nabídka akcí v obou enginech. Po každé akci se ověřuje klíč, import, undo a
opakované provedení. Oba enginy používají stejné volby řízené testem a
stejné rozdání. U náhrad je v Pythonu použito pořadí vstupních operací.

V předchozí verzi 7 při 128 trajektoriích a hloubce 8, z 1&nbsp;001 opakování
v Release na
připraveném stavu, měl search s rosterem 120 karet medián 30,0 µs
(382 posunů). Kořen na začátku kola měl medián 38,7 µs (996 posunů).
Časy zahrnují volání přes `ctypes` a vynechávají sestavení referenčního
stavu. Rozpočet a akční nabídky se liší od produkčního IS-MCTS.

## Sestavení ve Windows

Příkazy se spouštějí z kořene pracovní kopie větve `main`. Pro
diferenciální test musí `python` používat prostředí se závislostmi Cards.

```powershell
$cardsPython = (Get-Command python).Source
cmake -S . -B Cards/artifacts/cpp-priority-build -G "Visual Studio 17 2022" -A x64 "-DCARDS_PYTHON_EXECUTABLE=$cardsPython" "-DCARDS_PYTHON_REFERENCE_DIR=$cardsReference"
cmake --build Cards/artifacts/cpp-priority-build --config Release
ctest --test-dir Cards/artifacts/cpp-priority-build -C Release --output-on-failure
Cards/artifacts/cpp-priority-build/Release/cards_native.exe --auto
```

Spuštění bez `--auto` umožní zvolit akce prvního hráče. Ke hraní dema
stačí exe a nativní knihovna ve stejném adresáři. Vlastní balíčky používají
řádky jako `4 Shock` a volitelnou hlavičku `Deck`.

```powershell
Cards/artifacts/cpp-priority-build/Release/cards_native.exe --auto --decks first.txt second.txt --seed 2026
```

Volby pro search lze uvést přímo při spuštění.

```powershell
Cards/artifacts/cpp-priority-build/Release/cards_native.exe --search ismcts --worlds 4 --iterations 128 --depth 8 --selection puct
```

`--search pimc` vybírá nativní režim s oddělenými stromy. `--worlds 0`
vybírá původní UCT s plnými informacemi. Výchozí IS-MCTS používá UCT.
Testy ověřují sdílení i pod kořenem a shodnou volbu i čítače po změně
skutečného pořadí skrytých karet, obsahu nepozorované soupeřovy ruky
a herního seedu. V Release doběhlo 10 automatických nativních partií se
starter balíky a dalších 36 partií s obměněnými seedy a balíky včetně
Azoriusu. Všechny zahrnovaly boj.

Referenční měření nativního UCT lze zopakovat s volitelným výběrem `--case`.

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path Cards)"
python -B Cards/native/checks/differential.py Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --repeat 1001
```

Přehrání celých partií lze spustit samostatně.

```powershell
python -B Cards/native/checks/setup_differential.py Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --duels
python -B Cards/native/checks/setup_differential.py Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --duel-matrix
```

Rozšířená matice porovnala všech 36 uspořádaných dvojic pěti starter
balíků a Azoriusu, včetně stejných balíků proti sobě. Shodovalo se
15 451 herních voleb a 72 úvodních voleb po rozdání. Kontrola porovnává
stav a úplnou nativní nabídku akcí s odpovídajícími Python volbami.
Každou akci kontroluje také přes import a undo.

Matice odhalila tři rozdíly, které jsou nyní součástí běžného `--duels`.
Dočasné bonusy v cleanupu vyprší už před nabídkou odhozu a označené
zranění se smaže po odhozu. Import starší pozice u odhozu již vypršené
bonusy odstraní. Malakir Cullblade stojí `{1}{B}`.
Nightmare má velikost podle počtu Swampů i během vyhodnocení zranění,
které sníží jeho hráči životy pod nulu.

## Turnaj nativních agentů

Z kořene pracovní kopie po sestavení Release:

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path Cards)"
python -B -m game.bin.tournament --native-library Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --agent1 native-ismcts --deck1 green --agent2 native-pimc --deck2 blue --mcts-known-decks --rounds 3 --seed 13
```

Každý seed se odehraje dvakrát a hráči se vystřídají na začátku. C++
provádí pravidla, generování akcí, vzorkování, výběr i posuny partie.
Pro vlastní seznam karet lze do `--deck1` nebo `--deck2` předat cestu,
například `Cards/data/decks/control/azorius_stage1.txt`.
Výchozí rozpočet je 128 trajektorií rozdělených mezi čtyři vzorkované světy,
hloubka 8, UCT a až osm kroků pro ustálení konce trajektorie.
`--native-settings` přijímá JSON s klíči `worlds`, `iterations`, `depth`,
`selection` a `settlement_steps`. Volba `puct` používá rovnoměrný prior.
Volba `heuristic_puct` počítá prior z informací aktéra přímo v C++.

Výchozí výstup zůstává v paměti. `--output` zapíše souhrn turnaje
a `--log-matches` přidá JSONL s rozhodnutími a čitelný TXT. Záznam
rozhodnutí obsahuje počty akcí, trajektorií, posunů a uzlů. Dva druhy
nativního agenta lze kombinovat. Soupeř využívající Python řadič
vyžaduje propojení rozhodovacích rozhraní obou enginů.

V Release dokončil párový turnaj s PUCT 24 partií, celkem 10 097 voleb
a 209 664 trajektorií. Samostatný test přes turnajový příkaz ověřuje
obě pozice začínajícího hráče, limit počtu voleb a výstupní soubory.

## Exil, přesuny a změna kontroly

Exil je samostatná veřejná zóna v nativním stavu a v informačním klíči
IS-MCTS. Při návratu z exilu do ruky zůstává identita karty veřejně známá.
Vložení karty na vršek knihovny ruší znalost zakrytého prefixu.
Diferenciální test porovnává devět přesunů s Python `MoveCardOperation`
včetně prostředku knihovny, odpojení aury, nové inkarnace po návratu
z exilu, triggeru smrti, importu a undo.

Vlastník karty určuje příslušnost k balíku a cílovou soukromou zónu.
Změna kontroly permanentu aktualizuje jediný bit nativního stavu.
Kontrolující hráč se používá při platbě manou, aktivaci, útoku,
blokování, odtapování a vyhodnocení pravidel. Schopnost na zásobníku
uchovává kontrolujícího hráče z okamžiku svého vzniku. Diferenciální
test ověřuje legální seslání pomocí převzaté země a trigger World
Shapera, jehož kontrolující hráč se při přesunu do hřbitova změní.
Připravený vstup na bojiště nastavuje kontrolujícího hráče, tapnutí
a +1/+1 žetony před sběrem triggerů. Stejnou cestu používá World Shaper
pro návrat zemí tapnutých. Test ověřuje i vstup Spiritual Guardiana
pod kontrolu druhého hráče a jeho zisk životů.

`cards_priority_move_card`, `cards_priority_enter_battlefield` a
`cards_priority_change_control` přijímají
pravidlové operace v otevřené prioritě aktivního hráče. Přesuny na zásobník
a ze zásobníku procházejí sesláním, resolucí a rušením kouzel.
V deklarativních pravidlech používají přesuny a změna kontroly stejný
nativní kód.

## Náhrady změn zóny a nativní heuristický PUCT

`cards_priority_install_zone_replacement` registruje až osm náhrad
odchodu z bojiště do ruky, hřbitova nebo exilu. Náhrada může platit pro jednoho
kontrolujícího hráče nebo pro oba a mít omezený počet použití.
Při souběžném odchodu bytostí se zdroje spotřebují nejdříve pro
aktivního hráče. Z navazujících náhrad se každá použije nejvýše jednou
pro původní přesun. Nižší číslo má přednost. Mezi náhradami se stejnou
prioritou vybírá kontrolující hráč dotčené karty. Volitelnou náhradu
může přijmout nebo odmítnout. Odmítnutí ponechá počet použití a engine
ji znovu nenabídne pro tentýž přesun. Pokud několik jeho
současně odcházejících bytostí může spotřebovat omezenou náhradu, volí
jejich pořadí po jedné. Po aktivním hráči vybírá soupeř.

Nahradí-li se přesun do hřbitova exilováním, engine nevytvoří trigger
smrti. Počty použití jsou součástí plochého stavu, undo, exportu a
veřejné identity IS-MCTS. ABI 19 exportuje i čekající rozhodnutí, původní
akci, menu a dosavadní volby. Při pokračování se vykoná původní akce se
zaznamenanými volbami přes tentýž pravidlový kód. Při dosažení další
volby vrátí undo log stav na začátek akce a obnoví rozhodovací kontext.
Pro toto pozastavení se neuchovává kopie světa navíc.

`cards_priority_install_player_replacement` přidává až osm pravidel pro
zranění hráče nebo lízání. Podporované transformace jsou prevence a
násobení zranění, vynechání jednoho líznutí a přesun vrchní karty do exilu
místo líznutí. Pravidlo může platit pro určeného hráče nebo pro oba, být
volitelné, spotřebovávat omezený počet použití a vypršet při cleanupu.
Prevence může mít společný rozpočet napříč událostmi. Dotčený hráč volí
pořadí konkurenčních náhrad a při boji může určit, který současný zásah
spotřebuje omezenou ochranu. Lifelink vychází z aplikované výše zranění.
Při nabídce náhrady líznutí se v rozhodnutí nezpřístupní vrchní karta.

Přenosné pozice obsahují aktuální rozpočty a volby. Diferenciální případy
ověřují oba směry pořadí prevence a násobení, odmítnutí volitelné náhrady,
boj se sdílenou prevencí a lifelinkem i exil místo líznutí. Nativní testy
ověřují IS-MCTS na přerušené bojové a lízací operaci a undo přes expiraci
pravidla.

`heuristic_puct` je dostupné v C++ CLI i turnajovém JSONu pro IS-MCTS
a PIMC. Oceňuje například zahrání země, smrtící zranění, zničení
bytostí, lízání a boj. Skóre převádí přes softmax s 5% rovnoměrnou
příměsí. Prior řadí první návštěvy a váží průzkum již navštívených
akcí. Diferenciální test ověřuje spotřebu náhrady proti Pythonu.
Testy search ověřují stejnou volbu, práci a hodnotu při změně skryté
soupeřovy ruky a knihovny.

`cards_priority_search_report` poskytuje nabídnuté kořenové akce,
jejich počty návštěv a průměrnou hodnotu z jednoho průchodu. PIMC
průměruje navštívené světy se stejnou vahou. `--log-matches` ukládá
řádky do `details.root_statistics` v JSONL. Z návštěv lze sestavit
cílové rozdělení pro self-play. Zapojení do Python encoderu a trénovací
smyčky patří do zbývajícího portu.

### Náhrady zranění bytosti

ABI 23 rozšiřuje stejný plochý záznam náhrady o konkrétní bytost
vázanou na slot a revizi zóny. Prevence a násobení fungují pro zranění
od kouzla, efektu i v boji. Vybírá aktuální kontrolující hráč
zasažené bytosti. Rozpočet štítu se spotřebovává podle zvoleného
pořadí zásahů do tohoto cíle. Plně zabráněný zásah nezpůsobí
lifelink, deathtouch ani záznam zásahu pro triggery.

Odchod bytosti z bojiště náhradu ukončí. Čekající rozhodnutí
obsahuje cíl zranění, takže pozici lze exportovat a znovu načíst
i během volby pořadí. Spotřeba štítu, ukončení i přerušená volba jsou
vratné přes undo. Rozpočty náhrad bytosti jsou vázané na jeden cíl.
Pythonový resolver umí popsat i obecné predikáty, zdrojově vázané
náhrady a rozpočty sdílené více různými cíli.

#### Měření režie náhrad zranění

Tři Release buildy v obou měřeních používají stejný kompilátor.
Referencí je původní ABI 22. Mezikrok ABI 23 přidává cílené náhrady
do kouzel a efektů a přenáší cíl v přerušené operaci. Finální build
připojuje boj, řazení zásahů a ukončení při odchodu bytosti z bojiště.

Na 54 shodných kořenech bez instalovaných náhrad ze dvou partií
Green IS-MCTS proti Blue PIMC se seedem 13 se shodovaly zvolená akce,
hodnota, uzly i posuny. Vždy 128 iterací, 4 světy, depth 8, heuristic PUCT.
Replay historie byl při měření vypnutý. Čas je součet mediánů devíti
měřených opakování každého kořene. Pořadí buildů se střídalo.

| Build | Čas celého search v obou měřeních, ms | Režie proti původnímu buildu |
| --- | ---: | ---: |
| Původní ABI 22 | 91,81 / 93,39 | — |
| Náhrady v kouzlech a efektech | 93,72 / 95,16 | +2,1 % / +1,9 % |
| Navíc boj a životnost vazby | 92,80 / 95,13 | +1,1 % / +1,9 % |

Mikroměření opakuje nativní akci a undo přes ctypes. Jedna dávka má
5 000 opakování, každý údaj je medián 15 dávek. Pozice bez štítu měla
ve všech třech buildech po akci shodný stav.

| Pravidlový krok | Původní, µs | Mezikrok, µs | Finální bez štítu, µs | Finální se štítem, µs |
| --- | ---: | ---: | ---: | ---: |
| Resoluce Shocku na bytost | 0,92–0,95 | 0,93–0,96 | 0,93–0,97 | 1,05–1,08 |
| Zranění po rozdělení do dvou blokujících | 1,41–1,43 | 1,43–1,47 | 1,44–1,50 | 6,44–6,54 |

Boj se štítem zahrnuje druhou akci pro volbu pořadí, undo první části
a pravidlový replay. Kontrolní IS-MCTS ze stejné bojové situace se
štítem měl 6 uzlů místo 1 a trval 0,99–1,06 ms oproti 0,31–0,33 ms.
U Shocku se počet uzlů i posunů shodoval a čas stoupl z 0,21–0,22 ms
na 0,23–0,24 ms. U těchto pozic se mění pravidla a v boji i struktura
stromu. Běžnou režii při neaktivní mechanice popisuje první tabulka.

### Společné zpracování náhrad a vazba na poskytovatele

Přesun z bojiště, líznutí a zranění používají stejnou cestu pro
výběr i transformaci události. Resolver filtruje podle typu a cíle,
vybere skupinu s nejnižším číslem priority, nabídne případnou volbu
nebo souhlas a spotřebuje použití vybraného pravidla. Stejné pravidlo
se v jedné události posoudí nejvýš jednou, včetně odmítnutí. Potom
transformuje plochý záznam události a znovu vyhodnotí, které náhrady
jsou použitelné. Líznutí může skončit v ruce, v exilu nebo vynecháním.

ABI 24 přidává oběma záznamům náhrad volitelnou vazbu na poskytující
kartu, její slot, revizi a masku veřejných aktivních zón. Selektor
`replacement_provider_controller` sleduje aktuálního kontrolujícího
hráče poskytovatele. Při změně zóny instanci ukončí společná pravidlová
operace přesunu. Opětovný vstup je nová inkarnace. V instalované náhradě
může být poskytovatel a chráněný cíl odlišná karta. Vazba, počty použití
i rozpočty procházejí undo a exportem. V platném pohledu IS-MCTS se
poskytovatel označí veřejným odkazem.

Diferenciální test porovnává s Pythonem štít zranění i přesun do exilu
při změně kontroly poskytovatele, po jeho odchodu a po návratu. Vstup
s instalovanými náhradami po odchodu poskytovatele přijme i IS-MCTS.
Aktuální formát podporuje konečný seznam transformací. Libovolné
predikáty, výstupní posloupnosti operací a automatické připojení
náhrad ze statických abilit karet jsou samostatné části parity.

#### Režie společného resolveru

Dvě měření Release, 54 kořenů bez instalovaných náhrad ze dvou
partií Green IS-MCTS proti Blue PIMC, seed 13 a oba startující hráči.
128 iterací, 4 světy, depth 8, heuristic PUCT a vypnutý replay historie.
Pro každý kořen jedno zahřívací a devět měřených opakování se střídáním
pořadí čtyř buildů. Na všech kořenech se shodovala doporučená akce,
hodnota, uzly a posuny. Tabulka uvádí součet mediánů v každém procesu.

| Krok | Čas v obou měřeních, ms |
| --- | ---: |
| Původní řešení ABI 23 | 96,63 / 95,21 |
| Společný výběr náhrady | 97,42 / 96,58 |
| Navíc vazba na poskytovatele | 95,29 / 94,49 |
| Navíc společná transformace události | 95,99 / 94,84 |

Mikroměření přes ctypes porovnává jeden pravidlový krok a undo,
mediány 15 dávek po 5 000 opakováních. Filtry a zvolené možnosti dané
pozice byly stejné ve všech buildech.

| Aktuálně použitá náhrada | Původní, µs | Společný výběr, µs | Vazba, µs | Finální, µs |
| --- | ---: | ---: | ---: | ---: |
| Shock na chráněnou bytost | 1,06–1,08 | 1,06–1,07 | 1,08–1,09 | 1,06–1,10 |
| Volba zásahu pro omezený bojový štít | 6,55–6,62 | 6,70 | 6,57–6,77 | 6,56–6,85 |
| Přesměrování přesunu do exilu | 1,06–1,09 | 1,08 | 1,09–1,10 | 1,08–1,09 |
| Exil místo běžného líznutí | 0,99–1,00 | 0,99–1,02 | 1,00–1,03 | 1,02–1,03 |

V samostatném průchodu v jediném finálním buildu měl Shock při stejné
ochraně cenu 1,11 µs s globálně registrovaným štítem a 1,14 µs
s filtrem podle poskytovatele. Jednotlivé změny časů jsou malé vůči
rozptylu a měření běžného search neukazuje konzistentní režii celku.

### Podmínky nad událostí zranění

ABI 25 přidává do ploché definice náhrady `DamageCondition`.
Náhrada může omezit výši zranění včetně obou hranic, bojový či nebojový
původ a vztah kontrolujícího hráče zdroje k dotčenému hráči. U
kouzla nebo schopnosti pochází kontrolující hráč z kontextu resoluce.
U bojového zásahu, fightu a efektu, kde zranění uděluje zvolená bytost,
pochází z kontextu této bytosti. Shock seslaný během fáze boje má
nebojový původ.

Resolver znovu kontroluje výši po každé transformaci. Například
preventivní štít pro 3 až 4 body se na Shock za 2 nejprve nenabídne.
Po vynásobení zranění na 4 se stane použitelným i s dřívější
kategorií priority. CTest porovnává oba druhy zdroje, vlastní i
soupeřovo zranění a přijetí volitelného štítu po vynásobení s Pythonem.
Ověřuje také import čekající volby a rollback.

Při hledání omezených náhrad pro souběžný boj engine předem odfiltruje
nebojové náhrady a neslučitelného kontrolujícího hráče. Meze výše
zranění zkontroluje až v resolveru, protože dřívější transformace
může částku změnit. Otisk informačního uzlu zahrnuje podmínky
instalovaných náhrad. Vzorkování zůstává na stejné implementaci.

#### Cena jednotlivých podmínek

Stejné pozice a rozpočty jako v předchozím měření resolveru.
Dva Release procesy a 54 shodných kořenů bez instalovaných náhrad.
Každý search dokončil 128 trajektorií. Ve všech buildech se shodly
akce, hodnoty, počet uzlů a počet posunů. Součty mediánů devíti
opakování na kořen jsou níže.

| Build | Čas v obou měřeních, ms |
| --- | ---: |
| Původní ABI 24 | 94,78 / 94,08 |
| Meze výše zranění | 94,53 / 94,36 |
| Navíc původ a vztah kontrolujícího hráče | 94,59 / 93,76 |

Samostatné kroky měřené přes ctypes zahrnují akci a undo. U bojového
štítu se započítává také volba zásahu. Tabulka uvádí rozpětí mediánů
dvou průchodů, v každém 15 dávek po 5 000 opakováních.
Podmínky v testovacích situacích propustily stejné zásahy.

| Aktivní štít | Původní, µs | Meze výše, µs | Všechny podmínky, µs |
| --- | ---: | ---: | ---: |
| Shock na chráněnou bytost | 1,06–1,08 | 1,06–1,07 | 1,07–1,09 |
| Volba zásahu pro bojový štít | 6,39–6,50 | 6,51–6,53 | 6,54–6,68 |

### Rozpočet náhrady sdílený více cíli

ABI 26 rozšiřuje `PlayerEventReplacement.damage_targets` o výběr
všech bytostí nebo hráčů i bytostí. Stávající filtr dotčeného hráče,
vazba na poskytovatele a podmínky zranění se aplikují na každý zásah.
Jedna instance sdílí rozpočet a počet použití napříč odpovídajícími
zásahy a cíli. Konkrétní cílová bytost zůstává samostatnou volbou
rozsahu pravidla.

Boj, fight a existující skupinové zranění od efektu sbírají při aktivní
sdílené náhradě souběžné zásahy do dávky. Pořadí se určí nejdříve pro
aktivního hráče a potom pro soupeře. Pokud může omezená náhrada zasáhnout
vícečlennou skupinu, dotčený hráč volí pořadí zásahů v této skupině.
Po určení pořadí se přepočtou částky a odečtou spotřebované zdroje.
Původní souběh zranění, lifelinku a vyhodnocení smrti zůstává zachovaný.
Při řazení se používají statické filtry náhrady. Výše se vyhodnocuje
v resolveru, kde ji může změnit předchozí transformace.

Při trample může hráč použít stejný štít buď na zásah do blokující
bytosti, nebo na přebytek jdoucí do hráče. Nativní akce `order_damage_packet`
si pro replay ponechá ID zásahu a nese skutečný zdroj i cíl. Po načtení
pozastaveného rozhodnutí se oba údaje odvodí z veřejných vztahů pozice.
IS-MCTS používá v klíči akce zdroj a cíl. Diferenciální testy proti
Pythonu ověřují obě volby trample, štít omezený na bytosti, spotřebu
napříč hráči, skupinový zásah Siege Dragona a fight i po převzetí
kontroly nad jedním účastníkem. Testy pokrývají import, undo a IS-MCTS.

#### Měření sdíleného štítu

Stejný rozpočet a 54 kořenů jako u podmínek zranění. Devět měřených
opakování po zahřátí, dva procesy. Součty mediánů, akce, hodnota,
posuny a uzly se porovnávaly na stejných pozicích bez náhrad.
Mezikrok držel u každého zásahu zdroj, cíl a částku. Kompaktní verze
drží částku a bitovou masku. Identitu zásahu odvozuje stejná funkce
pro výpočet i pro obnovu pozastavené volby. Pole zásahů tak tvoří
2 KiB místo 6 KiB. Měření neposkytlo stabilní zrychlení samotného
zmenšení polí.

| Build | Součet mediánů běžných searchů, ms | Search v pozici s trample, ms |
| --- | ---: | ---: |
| Původní, štít na blokující bytosti | 88,46 / 87,52 | 0,337 / 0,332 |
| Sdílený štít, úplné záznamy zásahů | 87,23 / 86,59 | 0,901 / 0,896 |
| Sdílený štít, kompaktní záznamy | 87,85 / 86,98 | 0,900 / 0,893 |

U trample je pozice před rozdělením zranění. Ochrana jednoho cíle
měla 989 posunů a jeden uzel. Sdílený štít měl 969 posunů a pět
uzlů díky volbám spotřeby. V mikroměření téže situace s pevným
rozdělením a s volbou ochrany blokující bytosti stál krok včetně
undo 1,22–1,23 µs se štítem vázaným na bytost a 6,91–7,00 µs
se sdíleným štítem. Druhá varianta zahrnuje další rozhodnutí a replay.

## Hra člověka proti nativnímu vyhledávání

Z adresáře `Cards` v pracovní kopii `cpp-mcts`:

```powershell
python -m game.bin.play --native-executable artifacts/cpp-priority-build/Release/cards_native.exe --ai-agent native-ismcts --mcts-known-decks --human-deck green --ai-deck black
```

Příkaz spustí sestavený program `cards_native`. `native-pimc` přepne
vyhledávání na PIMC. Volby `--seed`, `--starting-player`, `--max-turns`
a `--max-decisions` se předávají nativní hře. `--native-settings` načte
stejné JSON nastavení jako nativní turnaje. Jiný build lze vybrat pomocí
`--native-executable`. Konzole ukazuje vlastní ruku, obě bojiště a
zásobník. Soukromé volby soupeře, například pořadí scry, zůstávají
skryté. JSONL záznam interaktivního nativního běhu ještě chybí.

## Dopředný průchod učených modelů

`cards_policy_value_predict` v C++ počítá logity nabízených akcí a
hodnotu pozice pro checkpointová schémata 1 až 4. Používá ploché řádky
entit a argumentů, indexy jejich vazeb a váhy původního checkpointu.
Taktické schéma skládá argumentový strom od nejhlubších potomků.

Pythonový IS-MCTS použije tento výpočet při nastavení `model_native_library`
na cestu k DLL vedle stávajícího `model_checkpoint`. Nastavení
`prior: "neural"` a `value_model: "neural"` vyberou, které výstupy
search použije. Sestavení hráčsky viditelných příznaků, trénink a Adam
zajišťuje stávající Python. CTest porovnává logity a hodnoty proti NumPy
po načtení checkpointu všech čtyř schémat a ověřuje volání z běžné herní
cesty Pythonového MCTS.

## Nativní encoder pro pooled v1

Nativní IS-MCTS může používat `neural_puct`. Encoder čte plochý stav
s ohledem na perspektivu hráče. Do sítě posílá 587 příznaků stavu a 3 276
příznaků na akci v pořadí Pythonového schématu v1. Zahrnuje vlastní ruku,
veřejné zóny, vlastnosti karet, zdroje many, vazby cílů a vazby na bojišti.
Ze skrytých zón soupeře vstupují velikosti. Celkový počet známých lokací
se odvozuje z viditelných karet a nativní evidence veřejně přesunutých
karet v rukou. Údaje Pythonové paměti po jiných typech událostí se mohou lišit.
Při generování statických tabulek se používají stávající Pythonové definice
karet. Při searchi běží encoder i dopředný průchod v C++. Menu používá
jeden opakovaně plněný vektor příznaků akce a ukládá jen výsledné logity.

Logity se převádějí na priory pomocí softmaxu. Síť hodnotí list z pohledu
hráče, který search spustil. Terminální stavy mají hodnotu podle výsledku
hry. Pro rozpracované složené volby, dočasné modifikátory s nedostupným
počtem efektů a menu bez odpovídajícího vstupu se používá heuristika.
Setup běží přes dosavadní PIMC s heuristikou. C++ a Python mohou zvolit
různé legální zdroje many, a pak se i příznaky platby mohou lišit.
Nativní turnajový JSONL při volbě `neural_puct` uvádí
`neural_priors`, `heuristic_priors`, `neural_values` a `heuristic_values`
pro jednotlivá rozhodnutí.

Z adresáře `Cards` po sestavení ABI 26 lze vyzkoušet uložený checkpoint:

```powershell
python -B -m game.ai.training.export_native_checkpoint runs/self-play-20261025/verified/training/checkpoint-0002.npz artifacts/policy-v1.pv
./artifacts/cpp-priority-build/Release/cards_native.exe --auto --search ismcts --selection neural_puct --pooled-model artifacts/policy-v1.pv
```

Pro `game.bin.play` lze volby předat přes `--native-settings` s obsahem
`{"selection":"neural_puct","pooled_model":"artifacts/policy-v1.pv"}`.
Odvozenou tabulku ověřuje test CTest `cards_native_encoder`. Ručně
lze z adresáře `Cards` nastavit `$env:PYTHONPATH = "$cardsReference;$(Resolve-Path .)"` a spustit
`python -B native/tools/catalog/generate_encoder_catalog.py --check`.

Test se stejným checkpointem porovnává vektory, logity a hodnoty
na 20 pozicích včetně skrytých karet, Counterspellu, více cílů a placení
manou z bytostí. Měření Release při 128 trajektoriích, čtyřech světech a
hloubce 8 používá medián sedmi dvojic po jednom zahřátí. Pořadí variant
se střídalo a žádná ze tří pozic nebyla použita jako test síly hry.

| Pozice | Heuristický PUCT | Neuronový PUCT | Nové posuny H / N | Priory síť / heuristika v N | Hodnoty síť / heuristika v N |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shock s plným počtem karet | 0,262 ms | 1,740 ms | 382 / 499 | 60 / 0 | 55 / 0 |
| Shock a připojená aura | 0,610 ms | 6,588 ms | 890 / 895 | 177 / 0 | 231 / 0 |
| Tactical Advantage po blokování | 0,412 ms | 0,693 ms | 1 015 / 1 015 | 1 / 0 | 15 / 239 |

Obě varianty mají stejný rozpočet. Změna hodnocení a priorů může změnit
výběr akcí a počet posunů. Terminální hodnoty se v posledním sloupci
nepočítají.

## Deep Sets a nativní schémata 2 až 4

Režim `neural_puct` načte checkpoint libovolného schématu 1 až 4 po exportu
do nativního formátu. Schéma 2 skládá entity karet, hráčů a zásobníku,
vazby mezi entitami a argumenty akcí. Schéma 3 přidává role a statické
i živé vazby mechanik. Schéma 4 zachovává podmínky a jejich vyhodnocení ve
stromu argumentů. Deep Sets používá stejné váhy i pořadí příznaků jako
Python včetně matice `wtree` ve schématu 4.

Sémantické tabulky se generují ze stávajících definic. Loader jednou
spočítá jejich embeddingy pro dané váhy. Simulace a sestavení živého
grafu běží v C++. Model zpracuje argumenty širokého menu po dávkách nejvýš
32 akcí. Jejich logity zachovávají původní pořadí menu.

Schémata 3 a 4 vyžadují dva výslovně povolené decklisty v pořadí hráčů.
Export přibalí profily sestavené existujícím `DeckProfiler`.
Start hry ověřuje shodu počtů karet v obou seznamech. Živý graf
pořád vychází jen z pozorovatelných objektů a počtů skrytých zón.

```powershell
python -B -m game.ai.training.export_native_checkpoint checkpoint.npz artifacts/policy.pv --decks white red
./artifacts/cpp-priority-build/Release/cards_native.exe --auto --decks data/decks/arena_anb/keep-the-peace.txt data/decks/arena_anb/goblins-everywhere.txt --selection neural_puct --model artifacts/policy.pv
```

Příkazy jsou pro adresář `Cards`. `checkpoint.npz` je cesta k uloženému
modelu schématu 3 nebo 4. Pro schémata 1 a 2 se při exportu `--decks`
vynechá. Interaktivní hra a turnaj používají v nastavení
`{"selection":"neural_puct","pooled_model":"artifacts/policy.pv"}`.

`cards_native_entity_encoder` porovnává vektory, vazby, hierarchii
argumentů a numerické výsledky na 19 pozicích pro každé schéma 2 až 4.
Pokrývá i změnu skrytých karet, pořadí logitů přes hranici dávky a
odmítnutí zaměněných decklistů. Pro změny definic lze z `Cards`
nastavit `$env:PYTHONPATH = "$cardsReference;$(Resolve-Path .)"` a spustit
`python -B native/tools/catalog/generate_entity_catalog.py --check`.

Nativní graf podporuje prioritní akce, krokové deklarace v boji, scry,
volitelné efekty a výběr jedné odhazované karty. Při výpočtu akce a hodnoty
zůstává heuristika k dispozici, pokud nativní krok obsahuje jen díl
složené volby Pythonu nebo stav sloučil dočasné efekty a ztratil jejich
počet. Příkladem jsou dílčí volby při rozdělování bojového zranění nebo
řazení triggerů. Trénink a export checkpointu běží v Pythonu.

Orientační Release mediány sedmi měřených searchů na schéma, 128
trajektorií, čtyři světy, hloubka 8. Váhy byly inicializované se stejným
seedem a osmi skrytými jednotkami. Modely mohou procházet různé trajektorie.

| Pozice | v1 | v2 | v3 | v4 |
| --- | ---: | ---: | ---: | ---: |
| Shock s plným počtem karet | 0,94 ms | 1,79 ms | 0,54 ms | 1,73 ms |
| Vazby lifegain a Hallowed Priest | 3,55 ms | 9,64 ms | 26,12 ms | 260,40 ms |

## Platební varianty a společné cesty pravidel

ABI 27 přidává statické platební varianty pro sesílání. Každá varianta
obsahuje úplnou cenu v maně, případnou cenu v životech a případný násobek
hodnoty `X`. Výběr hráče je součástí akce i položky na zásobníku. Platba
používá dosavadní solver zdrojů a zápisy přes undo log. Stejnou
reprezentaci používají Mutagenic Growth, Boros Recruit, Blaze a Burst
Lightning. Kicker Burst Lightning mění hodnotu existující instrukce
zranění. Běžné karty mají nadále jednu variantu a sdílejí kontrolu
dostupnosti many mezi kopiemi své definice.

Klíč používá 5 bitů pro variantu a 11 bitů pro `X`. V binárním rozhraní
je u seslání a kouzla na zásobníku uložen v poli `ability`; u aktivace
nebo triggeru pole nadále označuje schopnost. Uvnitř plochého stavu je
na zásobníku použit stejný slot, který u aktivací a triggerů drží
inkarnaci zdroje. Formát původně vyhrazený pro pevnou cenu nadále používá
nulu. Nativní naučené encodery pro nabídky těchto čtyř kouzel použijí
dosavadní návrat k heuristickým priorům. Referenční Python Burst
Lightning má pro dvě platební varianty dvě definice seslání.

Zónová náhrada nově může filtrovat i jinou výchozí zónu než bojiště.
Diferenciální test přehrává aktivaci Sanitarium Skeletona s náhradou
návratu ze hřbitova do ruky. Zranění z instrukce efektu nyní při
vyhodnocení používá lifelink a deathtouch zdroje. Hromadné zranění jedním
zdrojem přičte lifelink jednou podle celkového skutečného zranění.
Diferenciální scénář porovnává útok Siege Dragona očarovaného Eternal
Thirst včetně následných triggerů, importu a undo.

Na dvou původních pozicích, každé s 128 UCT trajektoriemi a hloubkou 8,
vyšly při měření stejné počty posunů. Medián pěti dávek po 250 hledáních
byl u Answered Shock 0,0463 → 0,0454 ms (590 posunů) a u Rabid Bite
0,0728 → 0,0712 ms (828 posunů). Jde o malé měření UCT nad jednou
pozicí, které pokrývá běžnou cenu.

## Režimy, platby aktivací a zóny v definicích

ABI 28 ukládá u seslání samostatný výběr režimu a platby. Režim obsahuje
popisek pro hráče, popis cílů a odkaz na neměnnou posloupnost instrukcí.
Return to Nature sdílí jednu instrukci zničení pro artefakty i enchantmenty
a třetí režim vybírá kartu ze hřbitova. Seslání, import rozložené pozice
a vyhodnocení používají vybraný režim. Nativní hrana stromu má 64bitový
kód i s režimem a platbou. Uzly IS-MCTS rozlišují veřejně zvolený režim.

Posloupnosti mají délku odvozenou ze statických dat. Opt, Storm Strike,
Bond of Discipline a Bad Deal sdílejí dosavadní provádění s pokračováním.
Režimy v této verzi podporují posloupnosti bez přerušení. Pro přerušitelný
režim je potřeba rozšířit uložený kontext o jeho klíč a vazby cílů.

Moltensteel Dragon používá stejné platební varianty při seslání i při
aktivaci. Zvolená aktivace uchovává platbu i na zásobníku. Pole pro
platby aktivovaných schopností se ve vykonávaném stavu přidává jen tam,
kde je v katalogu dané partie potřeba. Aktivace produkující manu stále
používají specializovaný solver a pevnou cenu.

Definice seslání podporují vlastní kartu v ruce, hřbitově nebo exilu.
Seslání Misthollow Griffina z exilu používá stejný generátor a executor
jako seslání z ruky. Definice aktivace mají masku povolených zón, do níž
patří bojiště, vlastní ruka, vlastní hřbitov a vlastní exil. Zóny
s právem tapnout či obětovat permanent jsou omezené na bojiště.

Na původních UCT pozicích při 128 trajektoriích a hloubce 8 vyšly
mediány pěti dávek po 250 hledáních 48,39 µs pro Answered Shock
a 75,11 µs pro Rabid Bite při stejných 590 a 828 posunech. Proti
dřívějším 45,4 a 71,2 µs jsou oba vzorky pomalejší. Jde o měření
z různých etap vývoje a stejných malých pozic.

### Rozšiřitelnost pravidel proti Pythonu

| Oblast | Co lze v C++ vyjádřit daty | Co ještě vyžaduje změnu enginu |
| --- | --- | --- |
| Složení schopnosti | Jednotlivé instrukce, statické posloupnosti a podmíněné kombinace režimů se dvěma cíli | Přerušení uvnitř režimu, více cílových vazeb a širší sdílený kontext napříč pokračováním |
| Cíle a ceny | Dvě samostatné vazby kouzla, typ, zóna a běžné filtry cíle, alternativní mana a životy, X, tapnutí, odhoz a oběť | Proměnná velikost skupin a vazeb, libovolné predikáty, volitelná kombinace několika nemana nákladů, barva colorless a náklady s původem many |
| Povolení | Více deklarovaných zón pro seslání nebo aktivaci | Oprávnění dočasně udělené konkrétnímu hráči, hraní cizí karty nebo země z jiné zóny a automatické vypršení při změně inkarnace |
| Události a náhrady | Známé události s vazbou na ID a inkarnaci, náhrady zranění, lízání a přesunů včetně přípravy vstupu | Libovolné predikáty a posloupnosti nahrazujících operací, úplný záznam posledních známých vlastností zdroje |
| Průběžné efekty | Vrstvy P/T, klíčových slov, dočasné kontroly a odebrání schopností, explicitní závislosti a aury | Odvozování závislostí a dynamický výběr příjemců, obecná trvání, vrstvy typů a kopírování |
| Kontrola stavu | Smrt bytostí, prohra na životy nebo lízání, připojení podporovaných aur | Obecné registrovatelné kontroly a pokrytí legend, typů s loyalty a jedových čítačů |
| Učení a rozhraní | Konečný výběr konzole a vyhledávání, výměna ploché pozice, údaje pro původní trénovací schémata | Kódování identity režimu, vazeb a rozdílných plateb do příznaků naučeného modelu, rozšířená importní validace nových dat |

Dlouhodobě se nabízí společný typovaný katalog pravidel, ze kterého se
generují statické deskriptory pro oba enginy. Překlad by při načtení
výslovně identifikoval nepodporovanou instrukci a konkrétní kartu.
Pythonové predikáty a callbacky by při převodu dostaly typované
podmínky, selektory a operace. Nativní kód pak může volit přímou cestu
pro obyčejné schopnosti a společný executor pro složité kombinace.
U průběžných efektů lze podle deskriptorů předpočítat závislosti a
invalidovat jen odpovídající pole. Identita zvolených akcí, pořadí
událostí a návrat po undo patří do společného diferenciálního replay.

## Společný katalog pravidel

Python a C++ nyní používají [stejný typovaný popis karet](../game/cards/rule_catalog.py)
pro celý kontrolní katalog. Popis odděluje kartu, cenu, cíle, režim,
instrukci a trigger. [Python adapter](../game/cards/control_cards.py)
z něj skládá existující schopnosti a operace. [Překladač pro C++](../native/tools/catalog/generate_rule_catalog.py)
generuje neměnné tabulky a pořadí nových ID. C++ simulace pracuje přímo
s těmito tabulkami. Existující ID a binární formát ABI 28 se zachovávají.

Přeneslo se 11 existujících karet včetně Counterspellu, Opt, platby
životy, hybridu, X, kickeru, modalit a sesílání z exilu. Elvish Visionary
je dvanáctá karta. Přidává se na konec sdíleného seznamu a její vstupní
trigger používá operaci líznutí v obou enginech. Nativní kontrolní test
porovnává i nabídky legálních akcí a návrat přes undo.

Překladač používá Python parser ceny many a z možností placení odvozuje
konkrétní kompaktní nativní požadavky. Například dvě hybridní značky
stejných barev dají tři různé počty zaplacených barevných symbolů.
Při nepodporované kombinaci hlásí jméno karty a důvod. Katalog nyní
vyjadřuje cíle jednotlivých režimů, nepřerušované režimy, pevné
posloupnosti s pokračováním, alternativní platby a vstupní trigger
s líznutím. Obecné vrstvy, nové typy náhrad a další varianty triggerů
vyžadují doplnit oba adaptéry a odpovídající pravidlo enginu. Stávající
starter katalog ještě používá své původní definice.

Po úpravě z adresáře `Cards` spusť generátory. CTest kontroluje také
aktuálnost obou vygenerovaných pravidlových souborů.

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path .)"
python -B native/tools/catalog/generate_rule_catalog.py
python -B native/tools/catalog/generate_encoder_catalog.py
python -B native/tools/catalog/generate_entity_catalog.py
```

## Společné přesuny mezi zónami

ABI 29 zavádí společný nativní postup pro přesun. Operace nese ID karty,
zdrojovou a cílovou zónu a údaje pro vstup na bojiště. Náhrady se
vyhodnotí před zápisem a mohou přesměrovat přesun, změnit kontrolujícího
hráče při vstupu, vstup tapnout nebo přidat +1/+1 čítače. Každé další
pravidlo vidí aktuální cíl a kontrolujícího hráče. Dostupné zóny pro
přesměrování zahrnují knihovnu, ruku, bojiště, hřbitov a exil.

Při současných úmrtích, millu, odhazování více karet následkem efektu
a návratu zemí vznikne nejprve seznam přesunů nad původní pozicí.
U sdílených omezených náhrad může dotčený hráč určit pořadí i tehdy,
když další pravidlo začne platit až po změně kontroly při vstupu. Smrt se rozpoznává podle výsledné zóny před odstraněním
první bytosti z bojiště. Aury se uklízejí a vstupní triggery se zachytí
po zápisu dávky. Kontrola stavu může po konečné náhradě zopakovat smrtelný
přesun. Většina běžných přesunů mimo bojiště volá přímo zápis nebo
aktualizaci vazeb knihovny. Žádný přesun nepotřebuje kopii pozice. Nová
pravidla, jejich rozpočty i rozpracované volby procházejí stávajícím undo
a exportem. Porovnávací testy zahrnují zrušený přesun při millu i při
odhazování a zrušená úmrtí po běžném poškození a deathtouch.

| Nativní UCT, 128 trajektorií a hloubka 8 | Posuny | ABI 28, µs | ABI 29, µs | Změna času |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 50,401 | 48,783 | −3,2 % |
| Rabid Bite | 828 | 77,742 | 75,499 | −2,9 % |
| Skeleton Recursion | 544 | 36,133 | 36,700 | +1,6 % |
| Visionary Draw | 981 | 68,620 | 69,597 | +1,4 % |

| Přesun a undo přes C ABI | ABI 28, µs | ABI 29, µs | Změna času |
| --- | ---: | ---: | ---: |
| Hřbitov → ruka bez náhrady | 1,051 | 1,074 | +2,2 % |
| Hřbitov → ruka přesměrovaný do exilu | 1,189 | 1,193 | +0,3 % |
| Bojiště → hřbitov přesměrovaný do exilu | 1,312 | 1,236 | −5,8 % |

Měřené pozice pocházejí z `Cards/native/checks/differential.py`. Nativní Release,
shodné volby a počty trajektorií i posunů. U každé pozice je uvedený
medián sedmi sériových dávek po 1 000 celých hledáních. Pro přesuny jsou
použity dávky po 25 000 párech přesun–undo. Časy zahrnují volání přes
ctypes. Referenční a nový build byly měřeny samostatně na stejném stroji.
Měření pokrývá malé UCT pozice a izolované operace. Čas celé partie
a IS-MCTS vyžaduje samostatné měření.

## Vrstvy statistik, poslední známé vlastnosti a složené volby

ABI 30 doplňuje typované instrukce ve společném katalogu. Python z nich
staví existující modifikátory a nabídky schopností. C++ používá neměnné
tabulky a ploché řádky, které zapisuje do stejného undo logu jako zbytek
pozice. Kontrolní definice Layer Ritual a Echo Warden kombinují všechny
tři průchody.

- **Vrstvy.** Na konkrétní inkarnaci bytosti lze zapsat přidání nebo
  odebrání klíčových slov, nastavení základních P/T, přičtení, násobení
  a výměnu P/T. Nastavení základních P/T překryje dřívější
  charakteristiku definující základní hodnotu. Nové změny uvnitř vrstvy
  používají pořadí zápisu. Stávající souhrnné bonusy a čítače zůstávají
  v původní reprezentaci a vyhodnocují se před novými změnami téže
  vrstvy. V katalogu mají nové operace trvání do cleanupu a vazba
  zaniká také při opuštění bojiště. Nativní pozice má 16 řádků změn.
- **Poslední známé vlastnosti.** Trigger, který je čte, získá před
  přesunem ID definice, vyhodnocené P/T a klíčová slova, +1/+1 čítače,
  poškození a tapnutí. ID zdroje, inkarnaci a kontrolujícího hráče
  už nese vazba triggeru. Záznam se přenáší z fronty na stack i do
  čekající volby a prochází importem a undo. Vestavěná instrukce
  vyzkoušená v obou enginech přičítá životy podle síly zdroje.
- **Volby a podmínky.** Vnořené větve vyber jednu a proveď všechny
  se při překladu rozvinou do konkrétních kombinací. Každá má stabilní
  ID ve stávajícím kódu akce. Podmínku lze připojit k dostupnosti
  režimu i k provedení instrukce. Lze skládat AND, OR a NOT nad
  typovanými porovnáními životů, tahu, fáze a při vyhodnocení také síly
  cíle. Při ztrátě jednoho cíle se vyhodnotí části se stále legálními
  vazbami. Kompilátor podporuje nejvýše 31 kombinací a dvě samostatné
  cílové vazby v jedné kombinaci.

Cílené porovnání kontroluje legální nabídky, neplatnou volbu předanou
přímo, vyhodnocení podmínky po změně cíle, zánik vrstev, import a undo.
Po návratu bytosti do stejného slotu stále rozhoduje síla původní
inkarnace. Samostatná kontrola IS-MCTS dokončila 32 trajektorií ve čtyřech
vzorkovaných světech na každé ze tří pozic s novou volbou, aktivními
vrstvami a triggerem se zachyceným zdrojem. Po každém hledání souhlasil
hash kořene. Úplná shoda architektury vrstev vyžaduje společné časové
pořadí i pro staré souhrnné modifikátory, závislosti pravidel, změny
kontroly a typů a kopírování vlastností. Podmínky jsou libovolně
skladatelné nad dostupnými čteními. Vlastní predikát Pythonu vyžaduje
doplnění odpovídajícího typovaného čtení nebo operace.

| Celý nativní UCT search | Posuny | ABI 29, µs | ABI 30, běh 1, µs | ABI 30, běh 2, µs |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 47,986 | 45,977 | 48,968 |
| Rabid Bite | 828 | 75,051 | 74,175 | 76,990 |
| Skeleton Recursion | 544 | 35,743 | 35,830 | 37,086 |
| Visionary Draw | 981 | 68,523 | 68,908 | 71,213 |
| World Shaper | 961 | 99,497 | 99,801 | 104,871 |
| Warden Discount | 980 | 57,667 | 55,218 | 57,060 |

Release, 128 trajektorií a hloubka 8. Jsou uvedeny mediány sedmi
sériových dávek po 1 000 hledáních. Každý kořen dokončil stejnou práci
a vybral stejnou akci jako před změnou. Opakovaný běh ukazuje rozptyl
mezi měřeními. Čas celé partie nebo IS-MCTS z těchto měření nevyplývá.

## Závislosti vrstev, dočasná kontrola a odebrání schopností

ABI 31 umožňuje ve společném katalogu pojmenovat změnu a uvést, které
změny stejné vrstvy jí mají předcházet. Python z deklarace vytvoří
závislosti existujících průběžných efektů. C++ vyhodnocuje závislosti
nad plochými řádky dané inkarnace. Časové pořadí rozhoduje mezi
dostupnými změnami a uvnitř cyklu. Chybějící závislost už pořadí
neblokuje. Samostatné aplikace jedné instrukce mají vlastní skupiny.

Vrstva kontroly uchovává základního hráče odděleně od výsledného a
výslednou hodnotu zapisuje do existujícího bitsetu kontroly.
Trvalá změna může mezitím upravit základ. Při vypršení vrstvy se přepočítá
výsledek a provede se běžná evidence změny kontroly. Vrstva odebrání
schopností ovlivňuje nové aktivace, manu, nové triggery a čtení statických
pravidel. Aktivace už uložená na stacku se může dál vyhodnotit.

Program triggeru může číst sílu, odolnost i počet +1/+1 čítačů původní
inkarnace. Společná definice Echo Keeper ověřuje dvě po sobě jdoucí
instrukce s odlišným čtením poté, co se karta vrátila na bojiště. Podmínky
instrukcí mohou nově číst také odolnost, označené poškození, čítače,
kontrolu a tapnutí cíle. Hranice 31 kombinací voleb se posunula na
rozsah kódu akce 32 767. Stejná kombinace má stále nejvýše dvě cílové
vazby. Samostatná kontrola kompilátoru vygenerovala strom s 32 kombinacemi.

Diferenciální testy pokrývají opačné pořadí dvou změn, cyklus, potlačení
nového triggeru, návrat kontroly při cleanupu, změnu základní kontroly,
zánik vrstvy při odchodu karty, export a import i undo. V obou enginech
prošla také uložená aktivace zdroje, který před vyhodnocením ztratil
schopnosti a změnil kontrolujícího hráče. Samostatný IS-MCTS dokončil
na třech nových kořenech 32 trajektorií ve čtyřech světech a po každém
hledání souhlasil hash kořene.

| Celý nativní UCT search | Posuny | ABI 30, µs | ABI 31, µs | Změna času |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 46,345 | 47,092 | +1,6 % |
| Rabid Bite | 828 | 74,108 | 75,468 | +1,8 % |
| Skeleton Recursion | 544 | 35,825 | 36,955 | +3,2 % |
| Visionary Draw | 981 | 69,439 | 69,602 | +0,2 % |
| World Shaper | 961 | 99,169 | 103,112 | +4,0 % |
| Warden Discount | 980 | 55,847 | 56,980 | +2,0 % |

Release, 128 trajektorií a hloubka 8. Mediány sedmi dávek po 1 000
hledáních. Oba buildy zvolily stejné akce a provedly stejné počty posunů.
Jde o samostatné série na stejném stroji, časový rozdíl proto zahrnuje
i rozptyl měření. Změny IS-MCTS a celé partie vyžadují vlastní srovnání.

## Změny typů a dynamické typové závislosti

ABI 32 přidává odebírání a přidávání typů bytost, země, artefakt
a enchantment na bojišti. Efektivní typ vstupuje do nabídek cílů,
boje, pravidel pro manu a kontroly smrtelného poškození. Čas od získání
kontroly se eviduje i u nebytostí, aby animovaná země dodržela pravidla
pro útok a schopnosti s tapnutím. Dříve zvolený cíl lze přenést přes
export a import i po ztrátě požadovaného typu. Jeho platnost se kontroluje
při vyhodnocení kouzla. Trigger může uchovat typy zdroje při odchodu.

Typové pravidlo může při aplikaci vybrat permanenty podle požadovaných
a vyloučených typů a kontrolujícího hráče. Resolver zjišťuje závislost
porovnáním množiny příjemců před a po vyhodnocení jiného čekajícího
typového pravidla. Po každém vyhodnocení znovu spočítá závislosti
zbývajících pravidel. Pořadí mezi dostupnými efekty a uvnitř cyklu
určuje timestamp. Výsledek se ukládá do odvozené cache, kterou ruší
změny příjemců, změny kontroly, pohyby mezi zónami, import a undo.

Diferenciální scénář ověřuje, že mladší pravidlo přidávající bytostem
typ artefakt umožní staršímu pravidlu vyhodnotit vzniklé artefakty jako
země. Ověřuje také vstup nové karty a změnu kontrolujícího hráče. Další
scénář zkouší animaci země, cílení podle typů, ztrátu typu před
vyhodnocením zranění, cleanup, import a undo. IS-MCTS s aktivními
dynamickými pravidly dokončil 32 trajektorií ve čtyřech světech při
125 posunech a po návratu souhlasil hash i vypočtený typ kořene.
Pro pozice s aktivními vrstvami používá nativní modelové vyhodnocení
stávající heuristický fallback, protože encoder neumí úplně převést
jejich sémantiku.

| Celý nativní UCT search | Posuny | ABI 31, µs | ABI 32, běh 1, µs | ABI 32, běh 2, µs |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 49,448 | 48,644 | 48,700 |
| Rabid Bite | 828 | 77,850 | 77,471 | 78,837 |
| Skeleton Recursion | 544 | 38,266 | 38,470 | 38,478 |
| Visionary Draw | 981 | 70,934 | 72,390 | 72,205 |
| World Shaper | 961 | 104,683 | 109,560 | 109,622 |
| Warden Discount | 980 | 57,826 | 60,385 | 59,751 |

Release, 128 trajektorií a hloubka 8. Mediány sedmi dávek po 1 000
hledáních. Oba buildy zvolily stejné akce a provedly stejné počty posunů.
Jde o oddělené časové série na stejném stroji.

## Podmíněné náhrady vstupu a vznik tokenů

ABI 33 umožňuje náhradě vstupu vyžadovat nebo vyloučit typy, omezit počet
připravených +1/+1 čítačů, ověřit tapnutí a omezit se na vlastní zdroj.
Typové podmínky použijí hypotetické bojiště s přicházející kartou a jejím
připraveným kontrolujícím hráčem. V jedné sadě kandidátních náhrad se
projekce vypočítá nejvýše jednou. Další náhrada může po změně hráče
nebo přípravy vstupu dostat odlišný výsledek.

Vytváření tokenů prochází stejným přepisem události. Nejprve se vyřídí pořadí
a náhrady celé skupiny, následně se vloží tokeny se schváleným vstupem
a nakonec se zachytí jejich triggery. Tvorba s konečným cílem mimo
bojiště nezanechá slot ani revizi. Import čekajícího rozhodnutí umožňuje
přehrát pořadí i potvrzení volitelné náhrady.

Diferenciální případy porovnávají s Pythonem kombinaci náhrad, změnu
kontroly mezi dvěma typovými projekcemi a vznik goblinů s přesměrováním
jednoho vstupu. Srovnávají i exportovaný stav a obnovu stavu přes undo.
IS-MCTS nad importovanou volbou volitelné náhrady dokončil 32 trajektorií
ve čtyřech světech při 242 posunech. Export kořene i hash zůstaly shodné.

| Celý nativní UCT search | Posuny | ABI 32, µs | ABI 33, µs |
| --- | ---: | ---: | ---: |
| Answered Shock | 590 | 48,616 | 48,105 |
| Rabid Bite | 828 | 79,486 | 76,849 |
| Visionary Draw | 981 | 74,891 | 73,635 |
| World Shaper | 961 | 113,819 | 107,890 |
| Warleader Lifelink | 995 | 50,967 | 50,033 |
| Confront Tokens | 995 | 53,919 | 51,989 |

Release, 128 trajektorií a hloubka 8. Každá hodnota je medián sedmi
dávek po 1 000 hledáních po jedné zahřívací dávce. Akce a posuny se
shodovaly. Jde o jednu časovou sérii na build a běžné kořeny bez
nových náhrad. Cena rozhodnutí s aktivními náhradami vstupu vyžaduje
samostatné měření.

## Kopie při vstupu, programy náhrad a vícenásobné vazby

ABI 34 přidává tři pravidlové cesty.

- **Vstup jako kopie.** `ZoneMoveTransform::copy_entry` může mít určený
  slot nebo nabídnout výběr z podporovaných permanentů na bojišti.
  `GameConfig.copy_entries` a `PositionImage.copy_entries` rezervují
  stav pro kopie. Karta uchovává původní a převzaté ID definice odděleně.
  Náhrady následující po kopii vidí převzaté charakteristiky. Triggery a
  aktivace na stacku uchovají použitou definici i po odchodu zdroje.
  Kopie pokrývají nativní netokenové příchozí permanenty a předlohy
  typu bytost, země a podporované ne-Aura permanenty.
- **Programy náhrad.** `EventProgram` je plochý zápis nejvýše 16 instrukcí
  pro zónové události, zranění a lízání. Podmínka podporuje porovnání,
  test bitů, AND, OR a NOT. Za ní může následovat více transformací
  stejné čekající události. Další náhrada vidí výsledek předchozí.
  Programy jsou součástí exportu, informační identity a undo.
  Pythonové callbacky a operace bez nativní instrukce vyžadují překlad
  nebo doplnění instrukcí.
- **Vícenásobné vazby složených módů.** Pro tři až 31 cílových vazeb se
  po výběru kombinace postupně vybírají cíle. Mana se platí po poslední
  vazbě. Stack uchovává ID a revizi každého cíle. Export sdružuje až 256
  vazeb nad rámec prvních dvou napříč celým stackem. Každý mód s neplatným
  cílem se přeskočí podle existujících pravidel řešení módů. Vazby do
  dvou cílů mají původní formát akce. Modelové vyhodnocení použije
  heuristiku v rozpracované volbě nebo při přítomnosti takové vazby na stacku.

Diferenciální scénáře s Pythonem ověřují kopii se změnou typu a
opožděným triggerem, podmíněnou posloupnost změn zranění a čtyři cíle
s jedním zneplatněným před vyhodnocením. Pokrývají taky obnovu čekající
volby a shodu stavu po undo. IS-MCTS na čekající volbě kopie i na
rozpracované vazbě dokončil po 32 trajektoriích ve čtyřech světech a obnovil
původní export i hash. Provedl 236 posunů u kopie a 160 u vazby.

| Celý nativní UCT search | Posuny | ABI 33, µs | ABI 34, běh 1, µs | ABI 34, běh 2, µs |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 48,105 | 49,006 | 51,051 |
| Rabid Bite | 828 | 76,849 | 78,789 | 83,389 |
| Visionary Draw | 981 | 73,635 | 73,885 | 76,047 |
| World Shaper | 961 | 107,890 | 114,316 | 115,114 |
| Warleader Lifelink | 995 | 50,033 | 50,040 | 50,554 |
| Confront Tokens | 995 | 51,989 | 53,012 | 52,599 |

Release, 128 trajektorií a hloubka 8. Mediány sedmi dávek po 1 000 hledáních
po jedné zahřívací dávce. Akce i počty posunů se shodovaly. ABI 33
pochází z předchozí série na stejném stroji. Tabulka měří nativní UCT nad
běžnými kořeny bez nových pravidel. Neizoluje cenu jednotlivých změn ani
čas celé partie.

## Kopie Aur a tokenů a sdílené programy náhrad

ABI 35 používá převzatou definici i pro tokeny. Fyzický příznak tokenu,
slot a vlastník při vstupu zůstávají zachované. Je-li token kopií země
nebo Aury, jeho výsledný typ určuje nabídky a boj. Triggery a aktivace si
při umístění na stack zapamatují definici a hráče potřebné pro vyhodnocení
i po zániku tokenu. Export čekajícího výběru předlohy funguje před přidělením
slotu vzniklému tokenu.

Kopie Aury používá hostitele připraveného v operaci vstupu. Převzatá
definice rozhoduje o výsledném připojení. Aura bez platného hostitele
se zpracuje při stavových akcích stejně jako v Pythonu. Převzatá
definice se zruší při odchodu z bojiště a odvozené masky se obnoví při undo.

`EventProgram` obsahuje rozsah v plochém úložišti pozice. Před
instalací přes `cards_priority_install_zone_program` nebo
`cards_priority_install_player_program` se nastaví volba
`event_programs` v `GameConfig` nebo v obrazu pozice. Pravidlo může
použít libovolnou část z celkových 512 instrukcí. Instalace při nedostatku
místa zhutní úložiště a uvolní instrukce vyřazených pravidel. Instalace
a případná kompakce podléhají undo. Pozice bez programů při hře tuto
kapacitu v runtime nealokuje.

Nativní instrukce přidávají kopírování při vstupu, výběr připraveného
hostitele, úpravu částky a čítačů, odtapnutí a zrušení přesunu. Program může
podmínit další skupinu změn hodnotami už upravené události. Informační
identita používá obsah programu. Fyzické umístění kódu v úložišti
ji tedy po zhutnění nemění.

Diferenciální ověření zahrnulo připojenou i nepřipojenou kopii Aury,
odchod hostitele, zánik tokenu s nevyhodnoceným triggerem, program
s 25 instrukcemi a kompakci při výměně 260instrukčního pravidla.
Samostatný IS-MCTS dokončil nad čekajícím výběrem předlohy tokenu
32 trajektorií ve čtyřech světech při 236 posunech. Export i hash
kořene po hledání souhlasily.

| Celý nativní UCT search | Posuny | ABI 34, µs | ABI 35, běh 1, µs | ABI 35, běh 2, µs |
| --- | ---: | ---: | ---: | ---: |
| Answered Shock | 590 | 49,962 | 49,721 | 52,869 |
| Rabid Bite | 828 | 79,603 | 79,840 | 89,514 |
| Visionary Draw | 981 | 75,784 | 75,068 | 85,987 |
| World Shaper | 961 | 111,360 | 111,624 | 119,776 |
| Warleader Lifelink | 995 | 49,614 | 52,270 | 55,215 |
| Confront Tokens | 995 | 54,108 | 54,618 | 54,487 |

Release, 128 trajektorií a hloubka 8. Mediány sedmi dávek po 1 000
hledáních po jedné zahřívací dávce. ABI 34 se měřilo před úpravami.
Všechny běhy měly shodné volby a posuny. Časy běžných kořenů bez nových
pravidel zahrnují rozdíly mezi samostatnými sériemi.

## ABI 36

- Kombinace módů obsahují indexy módů. Dřívější limit 31 přestal platit.
  Kouzlo s jednou skupinou různých cílů může omezit velikost skupiny manovým
  X. Výběr počtu a výběr jednotlivých cílů jsou dílčí kroky jednoho seslání.
  Engine ukládá ID a revizi cíle. Ověřený příklad vybírá až 40 bytostí.
  Export sdílí mezi všemi položkami stacku kapacitu 256 dalších vazeb.
  První dva cíle každé položky mají vlastní pole.
- Aura bez určeného hostitele vybírá legální připojení při vstupu. Pokud
  žádné nemá, z exilu zůstává v exilu a token nevznikne. Aura s dříve
  legálním připojením při odchodu hostitele podléhá stavové kontrole.
- Program náhrady líznutí může porovnat velikost ruky a vydat posloupnost
  líznutí a změn života. Vzniklá líznutí znovu podléhají dalším náhradám.
  Již použité náhrady se v rámci stejné posloupnosti neopakují.

Export pozice a Pythonové ctypes vazby používají nové ABI. Knihovnu je
potřeba znovu sestavit. Modelové priory pro proměnlivý počet cílů používají
heuristiku. Sdílený překladač zatím podporuje proměnlivou skupinu pro
úpravu síly a odolnosti bytostí.

| Nativní UCT search | Posuny | ABI 35, µs | ABI 36, µs |
| --- | ---: | ---: | ---: |
| Answered Shock | 590 | 49,348 | 48,998 |
| Rabid Bite | 828 | 79,230 | 78,589 |
| Visionary Draw | 981 | 73,753 | 72,632 |
| World Shaper | 961 | 109,106 | 108,940 |
| Warleader Lifelink | 995 | 47,287 | 46,198 |
| Confront Tokens | 995 | 50,102 | 48,762 |

Release, 128 trajektorií, hloubka 8. Mediány sedmi dávek po 250
hledáních se střídáním pořadí buildů po zahřátí. Volba, počet trajektorií,
uzlů a posunů se shodovaly. Jde o běžné kořeny z předchozího měření.
Finální ověření dokončilo 9 testů CTest a 114 cílených testů Pythonu.

## Nativní modulární agent

`native-modular` přímo hodnotí legální akce C++ enginu. Dává přednost
zahrání země, hodnotí kouzla a aktivace podle role a cíle a vynechává
opakování již vybrané schopnosti ve stejné fázi. Při boji vybírá bezpečné
útočníky a porovnává bloky v omezeném rozpočtu 512 deklarací. Při mulliganu
preferuje ruku se dvěma až pěti zeměmi a při odhozu upřednostňuje drahé
karty. Volba pracuje s vlastní rukou a veřejnou pozicí. V turnaji se
u tohoto agenta eviduje nula trajektorií a posunů search.

Pythonový `ModularAgent` používá vlastní generátor kandidátů a vlastní
pořadí remíz. Nativní port klasifikuje efekty z nativních instrukcí a
používá nativní generátor akcí. Integrační test porovnává konkrétní
volby na 11 pozicích a ověřuje celý turnaj proti stejnému agentovi i
proti nativnímu IS-MCTS a PIMC.

Z adresáře `Cards` na větvi `main`:

```powershell
python -B -m game.bin.play --native-executable artifacts/cpp-priority-build/Release/cards_native.exe --ai-agent native-modular --human-deck green --ai-deck white
python -B -m game.bin.tournament --native-library artifacts/cpp-priority-build/Release/cards_priority.dll --agent1 native-modular --deck1 white --agent2 native-ismcts --deck2 blue --mcts-known-decks --rounds 3 --seed 13
```

## Rozsah shody s Pythonem

V C++ lze spustit všech pět starter balíků a první hratelnou verzi
Azorius. `azorius_target.txt` je seznam cílového Modern balíku a vyžaduje
další definice v obou enginech. Do plné parity pravidlové architektury
zbývají ostatní copy efekty mimo vstup, kopírovatelné charakteristiky mimo
nativní katalog, širší množina typů a podtypů a dynamický výběr
příjemců a automatické odvození závislostí mimo typovou vrstvu,
obecná oprávnění pro hraní a aktivace mimo výchozí zóny, další typy cílů
a cen, přerušení během vyhodnocení složených módů, úplné poslední známé
vlastnosti zdroje pro triggery a širší pokrytí událostí a transformací
v nativních programech náhrad. Náhrady zranění mají
od ABI 26 i rozpočty sdílené více cíli. Vazba náhrady na poskytovatele a dynamický výběr jeho
kontrolujícího hráče jsou podporované od ABI 24. Podmínky výše,
původu a vztahu kontrolujícího hráče u zranění přidává ABI 25.
Starter a control balíčky
neobsahují artefakt.
U Goblin Trashmastera je ověřený průběžný bonus a absence nelegální
aktivace. K ověření samotné oběti pro zničení artefaktu je potřeba
referenční pozice s artefaktem.

Nativní IS-MCTS používá vlastní informační model pro podporovaný katalog
a při každém rozhodnutí začíná s čerstvým stromem. Vzorkování zohledňuje
pozorovanou veřejnou a vlastní soukromou historii v omezeném úseku.
Další práce na vzorkování je odložená do samostatné etapy po práci na
pravidlové paritě.
K úplné funkční shodě zbývá rekonstrukce od rozdání a model
pravděpodobnosti veřejných voleb soupeře, retence mezi rozhodnutími, celý rozsah Python
heuristik, úplná shoda modelových vstupů u složených rozhodnutí, smíšené turnaje
a nativní trénování.
