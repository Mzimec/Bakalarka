# Identita rozhodnutí v turnajovém MCTS

Kořeny 12, 17 a 18 pocházejí z turnajové partie `modular-vs-mcts-seed1-start1`.
Odpovídají výběru útočníků, blokujících a pořadí náhradních efektů. Runner
přehrává zaznamenaná rozhodnutí a kontroluje informační klíče partie.
Měřený search používá vždy čerstvý strom, 128 trajektorií celkem,
čtyři vzorkované světy a nastavenou hloubku 8 bez deadline. Kořeny
z této partie používají snapshoty a kompaktní reprezentaci faktů.

## Exkluzivní profil před změnou

Každá buňka uvádí wall čas a počet vstupů do měřené funkce. GC je
samostatná kategorie. Ve sloupci snapshotů jsou odečtené vnořené
skupiny, například popisy schopností.

| Práce | 12 útočníci | 17 blokující | 18 pořadí náhrad |
| --- | ---: | ---: | ---: |
| Celý profil | 3 950 ms | 11 471 ms | 2 653 ms |
| GC | 855 ms / 660 | 2 567 ms / 1 679 | 630 ms / 420 |
| Kopie světa | 722 ms / 27 | 1 998 ms / 78 | 370 ms / 12 |
| Snapshoty hráčů | 646 ms / 190 | 2 084 ms / 600 | 393 ms / 104 |
| Popis schopností | 303 ms / 2 277 | 1 024 ms / 7 393 | 220 ms / 1 358 |
| Balení a zmrazování strukturovaných dat | 137 ms / 944 | 477 ms / 3 508 | 80 ms / 500 |
| Klíče adres replay | 25 ms / 366 | 235 ms / 1 356 | 12 ms / 224 |

Snapshoty, popisy schopností, kopie a GC mají na těchto pozicích větší
časový podíl než přímé výpočty adresy replay. Profil zachycuje snapshotovou
cestu turnajového presetu. Počty zásahů cache živé karetní identity patří
k odlišné, volitelné runtime cestě.

## Úzká ablace klíčů replay

`_decision_digests` vybírá režim adresy před výpočtem klíčů. U jedné
strukturované volby s informací rozhodujícího hráče se použije deskriptor
této volby a identita jejího hráče. Původní kód ve třech větvích nejdřív
sestavil i otisky obecného menu a všech pohledů. Specializovaná větev pro
vynucené kroky tyto nadbytečné otisky už dřív vynechávala.

Srovnání před a po používá původní dvě metody z commitu `1e55e48` a jejich nové
protějšky ve stejném procesu. V každém kořeni proběhly dva časované
páry s obráceným pořadím. Profil před změnou a profil po změně
slouží zvlášť k porovnání počtu výpočtů.

| Kořen | Výpočty klíčů před → po | Bez profilování před (s) | Bez profilování po (s) |
| --- | ---: | ---: | ---: |
| 12 útočníci | 366 → 366 | 3,433 / 3,855 | 3,830 / 3,909 |
| 17 blokující | 1 356 → 1 348 | 10,286 / 11,269 | 11,012 / 10,691 |
| 18 pořadí náhrad | 224 → 192 | 2,300 / 2,453 | 2,148 / 2,347 |

Celé odpovědi a deset čítačů práce jsou v každém kořeni shodné.
Při samostatném ověření s 16 trajektoriemi se navíc shodovalo pořadí
pozorovaných adres replay a jejich nabídek u 132 callbacků se snapshoty
a 346 callbacků s živým čtením. Úspora 40 výpočtů v součtu tří searchů
je doložená. Časy search mají smíšený směr a plošné zrychlení nedokládají.

Cílené testy replay, trajektorií, nativních kandidátů a runtime
observations/digestu prošly ve 161 případech.

Surová data jsou v `Cards/artifacts/mcts-turn-identity-*.jsonl`.
V adresáři `Cards` lze profil aktuální snapshotové cesty spustit takto.

```powershell
$env:PYTHONHASHSEED = '0'
$turnLog = 'artifacts/runs/tournament-20261124-233814-627762/modular-vs-mcts-seed1-start1.jsonl'
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_identity --log $turnLog
```

## CPython a PyPy

Přenosný PyPy 8.0.1 (Python 3.12.15) používá stejný kód a závislosti
jako CPython 3.12.14. Běžný preset na PyPy skončí při měření velikosti
Python objektu přes `sys.getsizeof`. Pro čisté porovnání runner vypnul
uchovávání uzlů mezi searchi a odhad velikosti indexů pouze pro tento
benchmark, stejně na obou interpretech. Čas nezahrnuje start procesu
a přehrání partie do pozice. Každý interpreter vykonal tři plné searche
na každý kořen, postupně v jednom vlastním procesu.

| Kořen | CPython wall (s) | PyPy wall (s) |
| --- | ---: | ---: |
| 12 útočníci | 3,467 / 4,469 / 4,109 | 10,825 / 8,205 / 7,760 |
| 17 blokující | 10,944 / 10,668 / 10,571 | 17,066 / 14,646 / 12,723 |
| 18 pořadí náhrad | 2,473 / 2,534 / 2,345 | 3,401 / 3,209 / 3,183 |

Všech devět párů mělo shodnou odpověď, deset čítačů práce a počet
nativních vynucených kroků. PyPy se v průběhu série zahříval, ale i jeho
nejrychlejší vzorek byl na každém kořeni pomalejší než nejpomalejší
naměřený vzorek CPythonu. Nejvyšší vzorkovaná rezidentní paměť procesu
byla 107 MiB pro CPython a 255 MiB pro PyPy. Nejméně dostupné RAM během
měření bylo přibližně 2,20 a 2,01 GiB.

Pro stejnou sérii přidej do příkazu `--mode latency --repeats 3
--monitor-memory --without-retention`. Přenosný interpreter je v
`Cards/artifacts/pypy-8.0.1`.

## Sdílení statických popisů schopností mezi rozhodnutími

Snapshot už sdílí popis schopnosti v rámci jedné společné projekce.
Experiment `benchmarks.mcts_turn_ability_cache` přidává studenou cache
na dobu jednoho search. Naplní se až při vykreslení viditelné schopnosti.
Dočasný renderer bez hráče a světa přijímá přesné typy publikovaných
definic a prověřených částí pravidel. Odkazy na runtime, vlastní typy
a odlišné režimy projekce jdou původní cestou. Povolení vidět kartu,
seznam jejích aktuálních schopností, cíle na stacku i knowledge se dál
odvozují z aktuálního stavu. Limit je 128 definic a 8 KiB serializovaných
dat na definici.

- **Bajty** uchovávají nativní popis zakódovaný v interním formátu
  `marshal`. Při čtení vzniknou vlastní běžné kontejnery, takže karta
  může dál použít stávající cache celého řádku podle obsahu.
- **Frozen** uchovává hotový neměnný `Value`. Ušetří i jeho rozbalení,
  ale z vloženého `Value` už stávající serializátor nesestaví klíč
  celého řádku rychlou cestou.

| Kořen | Původní cesta, dva běhy (s) | Bajty, dva běhy (s) | Frozen, dva běhy (s) | Zásahy cache / definice |
| --- | ---: | ---: | ---: | ---: |
| 12 útočníci | 3,618 / 3,768 | 3,593 / 3,504 | 3,395 / 3,621 | 2 257 / 20 |
| 17 blokující | 10,328 / 11,246 | 10,053 / 9,913 | 10,665 / 10,948 | 7 372 / 21 |
| 18 pořadí náhrad | 2,690 / 2,286 | 2,192 / 2,095 | 2,574 / 2,160 | 1 334 / 24 |

Každý běh dokončil 128 trajektorií. Druhý běh obrací pořadí variant.
Všechny varianty zachovaly výsledek a deset čítačů práce. Bajtová cache
zkrátila součet mediánů z 16,97 na 15,68 s, tedy o 7,6 %. Samotná
zakódovaná data měla podle pozice 19–23 kB bez Python metadat.
Měření pochází z jedné partie a cache se zapíná pouze v benchmarku.

V samostatném běhu po 16 trajektoriích se každý výsledek cache porovnal
s popisem původního rendereru. Shodlo se 4 291 popisů na každou variantu.
Tato kontrola je mimo měření latence. Samostatné funkční ověření pokrylo
nezávislost rozbalených popisů, původní cestu při aktivní sémantické
projekci i změnu textu vlastního efektu mezi dvěma čteními.
Cílená sada statických definic, kompaktních a živých observations a
profilu prošla v 87 případech.

### Proč záleží na reprezentaci

Na kořeni 17 se při 64 trajektoriích počet skutečných renderů snížil
z 5 232 na 21 u obou variant. Bajty zachovaly přesně 24 106 zásahů
obsahové cache `ValueStore`; vkládání `Value` je snížilo na 16 188.
Exkluzivní čas snapshotů byl 1,334 s v referenci, 1,324 s s bajty
a 1,642 s s frozen variantou. Počty zásahů jsou součtem všech
sledovaných zásobníků strukturovaných faktů v searchi. Časy z tohoto
profilu mají instrumentační režii a vyhodnocují se odděleně od latence.

Surové výstupy jsou v `Cards/artifacts/mcts-turn-ability-cache-*.jsonl`.
V adresáři `Cards` lze měření zopakovat se stejným logem jako výše.

```powershell
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_ability_cache --log $turnLog
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_ability_cache --log $turnLog --mode validate --iterations 16 --repeats 1
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_ability_cache --log $turnLog --mode profile --iterations 64 --repeats 1 --roots 17
```

## Kopie světa a opakované obnovy

`mcts_turn_world_restore` rozlišuje úplné kopie sampled kořene, kopie
při ukládání checkpointu a kopie při obnově checkpointu. Zvlášť sleduje
počet obnov pracovní pozice a pauzy GC. Čas kopie může obsahovat GC.
Všechny varianty mají stejné zapnuté GC i stejné diagnostické hooky.

- **Copy** je běžná cesta, která vytvoří vlastní kopii sampled šablony.
- **Position** použije jednu pracovní pozici na sampled svět a při
  návratu obnoví její dynamickou část z uloženého receptu.
- **Journal** použije stejnou pracovní pozici a vrací evidované změny.
  Používá existující nativní journal bez experimentální hráčské cache.
  Příprava workeru a zápisové bariéry jsou uvnitř měření.

| Kořen | Copy, dva běhy (s) | Position, dva běhy (s) | Journal, dva běhy (s) | Úplné kopie copy → position nebo journal |
| --- | ---: | ---: | ---: | ---: |
| 12 útočníci | 3,591 / 3,848 | 4,355 / 3,741 | 4,688 / 4,256 | 27 → 4 |
| 17 blokující | 10,127 / 10,875 | 9,488 / 9,745 | 9,222 / 9,367 | 78 → 4 |
| 18 pořadí náhrad | 2,485 / 2,427 | 2,807 / 2,600 | 3,372 / 3,422 | 12 → 4 |

Ve všech třech kořenech šlo o kopie sampled šablony. Checkpoint se
v těchto searchech neukládal ani neobnovoval. Varianty dokončily 128
trajektorií přes čtyři světy se shodnou odpovědí a deseti čítači práce.
Druhé opakování má obrácené pořadí variant. Při blokování se všechny
čtyři workery přijaly a proběhlo 78 půjčení a návratů bez copy fallbacku.

Při blokování journal zkrátil medián času o 11,5 %. Čas GC klesl
z 2,31 na 1,10 s a vlastní návraty stály v součtu přibližně 0,12–0,14 s.
Příprava workerů stála 1,05–1,23 s a současně probíhalo sledování zápisů
během simulace. Při 12 a 27 obnovách měla příprava výrazný podíl v celém
search. Rozdíly mezi třemi pozicemi podporují oddělené měření podle počtu
obnov a složitosti grafu, zatím bez plošného přepnutí presetu.

Krátké diferenční ověření sledovalo na prioritě 6 a blokování 17 vždy
43 adres replay a nabídek. Adresy i nabídky se shodovaly včetně pořadí.
Na prioritě při 16 trajektoriích vznikl jeden checkpoint. Běžná cesta
mu předala svůj pozastavený svět. Position a journal naopak uložily
samostatnou kopii, protože vypůjčený svět dál používají. Proto se
samostatně eviduje fyzický čítač `checkpoint_copies`. Ostatní čítače
i odpověď se shodovaly.

V dodatečném jednom běhu každé varianty na prioritě 6 s rozpočtem 128
zůstaly tři checkpoint zásahy i celý výsledek shodné. Copy provedlo
71 kopií sampled kořene, 6 kopií při uložení a 3 při obnově checkpointu
za 12,460 s. Position i journal provedly 4, 11 a 3 a trvaly 13,423 s
a 14,237 s. Checkpoint může část úspory úplných kořenových kopií pohltit,
protože půjčený svět se musí vrátit do kořene a checkpoint mít vlastní
runtime.

### Připravený plán kopií

`planned_copy` zachovává úplné kopie. Pro každou neměnnou sampled
šablonu jednou připraví aliasy neměnných hodnot a při první kopii sestaví
plány pro již prověřené přesné typy záznamů. Každá další kopie má vlastní
memo pro runtime objekty. Checkpointy používají původní cestu.

| Kořen | Copy, dva běhy (s) | Plán, dva běhy (s) | Kopie kořene / uložení checkpointu / obnova checkpointu |
| --- | ---: | ---: | ---: |
| 6 priorita | 12,377 / 13,951 | 13,278 / 13,881 | 71 / 6 / 3 |
| 12 útočníci | 4,000 / 4,008 | 3,746 / 3,859 | 27 / 0 / 0 |
| 17 blokující | 10,315 / 11,604 | 11,010 / 10,480 | 78 / 0 / 0 |
| 18 pořadí náhrad | 2,399 / 2,418 | 2,367 / 2,338 | 12 / 0 / 0 |

Plán připravil přes čtyři tisíce záznamů na search. Zrychlení je malé
nebo smíšené a převažující produkční režim copy se nepřepíná.
Ve všech osmi párech se shodla odpověď i deset čítačů práce.
Cílené testy samplovaných světů, plánů kopií, checkpointů a journalu
prošly ve 135 případech.

Surové výstupy jsou v `Cards/artifacts/mcts-turn-world-*.jsonl`.
Spuštění z `Cards` se stejným turnajovým logem.

```powershell
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_world_restore --log $turnLog
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_world_restore --log $turnLog --variants copy planned_copy --roots 6 12 17 18
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_turn_world_restore --log $turnLog --roots 6 --repeats 1
```

## Pořadí triggerů a náhrad bez search

Nativní generátor úplného pořadí a generátor dalších položek ve
vícekrokovém pořadí teď nabízejí jen jednoho reprezentanta z výskytů
stejného runtime objektu. Pořadí nadále obsahuje každý výskyt. O volbě
rozhoduje identita objektu, takže dvě různé karty či instance stejného
efektu zůstávají odlišné. Při jediné úplné možnosti nebo jediném
reprezentantu aktuálního kroku použije MCTS svou běžnou nucenou volbu
a nepřipravuje sampled světy.

V kontrolovaném průchodu s šesti a osmi výskyty jedné operace se
nevzorkují žádné světy a nativní engine skutečně provede všech šest
nebo osm operací včetně odpovídajících událostí. Pokračuje standardní
zápis volby do historie agenta.

Audit `mcts_order_routing` přehrál dvě zaznamenané partie bílého
mirroru při seedu 1 a obou startovních stranách. U skutečných order
rootů porovnal výsledek stávající hráčské heuristiky se zaznamenaným
výběrem MCTS. Porovnání heuristiky se provádí při úplné nabídce již na
vstupu do search. Všechny původní akce pro účel auditu zůstaly v replay.

| Partie | Order searche | Úplná nabídka na vstupu | Shodná volba heuristiky | Prokázané přesné vynechání |
| --- | ---: | ---: | ---: | ---: |
| start0 | 7 | 7 | 6 | 0 |
| start1 | 8 | 3 | 3 | 0 |

Celkových 164,26 s pochází z historického čítače `search_ms`. U devíti
zpětně shodných voleb tvořil 87,78 s. Shodu dnes umíme rozpoznat při
zpětném srovnání s MCTS, proto tyto časy nejsou dosaženou úsporou.
U žádného ze 15 rootů nešlo o permutace jediného runtime objektu.
Výchozí nastavení používá MCTS i u vícečlenného pořadí triggerů.

U neshody na rootu 18 v partii start0 jsme v oddělených přehráních
vykonali obě pořadí vstupu dvou Cat tokenů. Sledované hráčské události
do dalšího `TriggerOrderRequest` se shodly, ale hráčský snapshot se lišil
v pořadí dvou útočících tokenů. Stejný počet tokenů proto nestačí jako
důkaz shodné informační hranice.

Cílená sada rozhodnutí, triggerů, náhrad a nativních bojových pokračování
prošla v 203 případech.

V adresáři `Cards` lze audit spustit nad oběma turnajovými logy.

```powershell
$env:PYTHONHASHSEED = '0'
$orderLog = 'artifacts/runs/tournament-20261124-233814-627762'
..\.venv\Scripts\python.exe -B -m benchmarks.mcts_order_routing "$orderLog/modular-vs-mcts-seed1-start0.jsonl" "$orderLog/modular-vs-mcts-seed1-start1.jsonl"
```

### Volitelná heuristika pro pořadí triggerů

`"heuristic_trigger_order": true` zapíná přímou volbu u živých
`TriggerOrderRequest` a jejich vícekrokové konstrukce. Agent použije
stávající hráčskou policy z nabízených legálních možností. Pro tyto volby
má policy aktuálně stejnou bodovou hodnotu a rozhodne stabilní pořadí
akcí. U progresivní nabídky vybírá z dostupných kandidátů. Následující
zpracování stacku i zapisování hráčské historie probíhá běžnou cestou.
Diagnostika uvádí `trigger_order_policy` bez přípravy světa a bez search.

V přehrání obou turnajových partií se zapnutou volbou se shodovalo všech
5 pořadí triggerů a všech 433 informačních klíčů. Ostatní výsledky search
se přebíraly z logu. Přímé volby trvaly 11,6 až 18,6 ms, dohromady asi
73 ms. Původní log při nich evidoval 65,78 s uvnitř search.
Výsledek pokrývá dvě konkrétní partie se zaznamenanými ostatními volbami.
Cílená sada prošla ve 150 případech.
