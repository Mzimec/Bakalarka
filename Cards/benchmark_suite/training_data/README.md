# Audit současných tréninkových dat

[Nový tréninkový postup a ověřovací běh](TRAINING_PIPELINE.md) popisují
sběr s historií, Q hodnotami a taktickými výřezy.

Audit pokrývá dataset `native-training-anb-500` pro společný Deep Sets v2
model. Jeho učitelem byl heuristický IS-MCTS se 32 trajektoriemi, čtyřmi
světy, hloubkou osm a až osmi kroky ustálení. Oba hráči měli stejný search.
Podpora heuristického učitele zahrnuje pravidlové přechody, které encoder
neumí uložit do tréninkového příkladu.

## Reprodukce

Z kořene repozitáře, s Pythonem a NumPy. Pro replay je potřeba původní
DLL učitele a Python reference používaná nástrojem `train_native.py`.
Umístění reference lze nastavit přes `CARDS_PYTHON_REFERENCE` stejně jako
v návodu k tréninku.

```powershell
$python = '.venv/Scripts/python.exe'
$training = 'Cards/artifacts/native-training-anb-500'
$run = 'Cards/benchmark_suite/training_data/runs/my-audit'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -B Cards/benchmark_suite/training_data/audit.py --data "$training/dataset" --teacher "$training/native-teacher.dll" --output $run --replay-per-matchup 10
```

Bez `--teacher` příkaz vyhodnotí jen uložené shardy. Parametr
`--replay-per-matchup 10` přehraje deset rovnoměrně rozložených původních
tréninkových seedů z každé dvojice balíků. Při replay se kontroluje SHA-256
učitelské DLL proti manifestu. Výstupní `audit.json` uchovává souhrny po
splitech, fázích, rozhodnutích a dvojicích balíků. Každý běh použij s novou
výstupní složkou pod `runs/`.

## Co je v uložených datech

| | Trénink | Validace |
| --- | ---: | ---: |
| Partie | 5 000 | 500 |
| Pozice | 30 000 | 3 000 |
| Pozice z jedné partie | 6 | 6 |
| Dvojice různých ANB balíků | 10 | 10 |
| Výhra / prohra / remíza v cíli value | 14 997 / 14 997 / 6 | 1 500 / 1 500 / 0 |

V každé partii byly uloženy tři pozice za každého hráče. Seedy splitů
se nepřekrývají, ale oba splity obsahují všech deset stejných dvojic
balíků a stejnou politiku učitele. Vyvážené výsledky value vyplývají
z odběru od obou hráčů. Jednotlivé matchupy mohou být nerovnoměrné.
V tréninku například bílý vyhrál proti červenému 356 z 500 partií.

Policy má jako cíl normalizované návštěvy. V každé uložené pozici se
návštěvy sečetly na 32. Value je výhra, prohra či remíza z pohledu hráče,
který v pozici rozhoduje. Výsledek se opakuje ve všech třech příkladech
hráče v téže partii. Shardy obsahují featury a výsledky. Q jednotlivých
akcí, hodnota učitele v kořeni a obraz herního stavu by vyžadovaly nový
sběr nebo opětovné přehrání původních partií.

### Jaké situace převažují

| Tréninkový výřez | Pozice | Podíl |
| --- | ---: | ---: |
| První hlavní fáze | 15 498 | 51,7 % |
| Krok deklarace útočníků nebo blokujících | 10 423 | 34,7 % |
| Hráč rozhoduje ve svém tahu | 26 282 | 87,6 % |
| Nabídka přesně dvou akcí | 19 888 | 66,3 % |
| Neprázdný zásobník | 746 | 2,5 % |
| Druhá hlavní fáze nebo konec tahu | 357 | 1,2 % |
| Různé zakódované cíle pro akci se stejným zdrojem a sémantikou | 3 951 | 13,2 % |

Výřezy se překrývají. Medián herního tahu je devět, medián počtu nabídek
jsou dvě a 90. percentil má pět nabídek. Nejnavštěvovanější akce získala
v mediánu 23 z 32 návštěv. Alespoň 80 % návštěv jedné akci připadlo v
12 890 pozicích (43,0 %). Jen v jedné pozici byla některá akce bez návštěvy.
Počáteční pokrytí kandidátů samo o sobě nezaručuje spolehlivý odhad jejich Q.

V první hlavní fázi byl pass mezi akcemi s nejvyšším počtem návštěv v
593 z 15 159 uložených prioritních rozhodnutí, kde šlo passovat. Ve druhé
hlavní fázi v 194 z 231. Čísla popisují preference učitele ve vybraných
pozicích s volbou. Z přepnutí fáze samotného se nedá odvodit, kdy měl hráč
čekat. Hodí se k tomu párové pozice s kontrolou následujícího boje.

V 89 pozicích (0,30 %) sdílela některá nejlepší akce přesně stejný
zakódovaný vstup s hůře ohodnocenou akcí. Audit porovnává řádek akce,
odkazy na entity a seřazené argumenty v rámci jedné pozice. Hledá tím
jisté kolize uložené reprezentace. Různé odkazy mohou po průchodu sítí
také splynout, takže číslo nepokrývá všechny možné nerozlišitelné volby.

### Co odfiltruje encoder

Replay 100 původních tréninkových partií dodal 5 835 callbacků s
vícemožnostním kořenem mimo úvodní volby. Na tomto vzorku žádný callback
nevypadl filtrem 2–64 akcí ani požadavkem, aby search pokryl alespoň dvě
akce. Encoder odmítl 907 kořenů (15,5 %). Všech 907 selhalo už při
zakódování stavu s prázdným seznamem akcí. Příčina tedy leží v typu
rozhodnutí nebo zvláštnostech pozice. Z kódu mezi ně patří třeba
dočasné změny vlastností a některé rozpracované volby.

| Rozhodnutí | Odmítnuté kořeny / callbacky |
| --- | ---: |
| Priorita | 217 / 3 455 |
| Útočníci | 373 / 1 570 |
| Blokující | 158 / 567 |
| Scry | 21 / 51 |
| Řazení triggerů | 68 / 68 |
| Rozdělení bojového poškození | 34 / 34 |
| Cíl triggeru | 34 / 34 |

Odmítnuté kořeny se do datasetu nedostanou. Tréninkový reservoir pak
udrží nejvýš tři příklady na hráče. Samotné shardy proto neumožňují
četnost odmítnutí zjistit. Replay testuje encoder na každém kořeni,
který prošel prvními filtry, bez ohledu na výběr do reservoiru.

## Priorita před další generací dat

1. Přidat podporu důležitých bojových a prioritních stavů, které dnes
   encoder odmítá, a při sběru zapisovat důvody odmítnutí.
2. Sledovat a cíleně doplňovat reakce na soupeřově tahu, pozice na zásobníku,
   rozhodnutí před a po boji a větší nabídky. Zachovat i reprezentativní
   vzorek běžných voleb pro hlavní validační skóre a reportovat taktické
   výřezy zvlášť. Pro value držet přirozený vzorek výsledků pro kalibraci.
3. V nové verzi záznamu uchovat učitelovy návštěvy i Q každé akce, hodnotu
   kořene, terminální výsledek a identifikátor partie. Pak jde samostatně
   ověřit cíl z výsledku hry, odhad učitele i jejich směs. Vyřazené decklisty
   a poziční reference připravit před tréninkem nové generace.

Naměřený výstup je v `runs/anb-500/audit.json`.
