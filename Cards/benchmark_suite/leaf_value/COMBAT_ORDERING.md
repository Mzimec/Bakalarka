# Řazení velkých bojových deklarací

Plochý UCT sestaví beze zkratek všechny deklarace, pokud je jich nejvýše
64. Na širším menu bere dvě krajní deklarace a zbývající návrhy losuje
reprodukovatelně ze seedu. Nový režim `uct-combat-ranked` při více
než 64 deklaracích vyhodnotí až 256 unikátních návrhů. Při větším prostoru
prohledá náhodné návrhy, návrh podle skóre jednotlivých akcí a jejich
lokální obměny. Šestnáct míst zůstává pro krajní a náhodné deklarace,
dalších 48 obsadí nejvýše ohodnocené kombinace. UCT dál vybírá z těchto
64 deklarací a hodnotí je uniformním dohráváním.

Heuristika čte veřejnou situaci. U útoku odhaduje poškození po blokování
a možné ztráty útočníků. U obrany spočítá neblokované poškození, průraz
a výměny těl. Počítá součet síly blokerů proti jednomu útočníkovi
a započítá zamezené poškození jen jednou. Odhad neobsahuje skutečné
reakce soupeře ani celý průběh triggerů. O jejich následcích rozhoduje
simulátor v UCT. Režim je výslovně heuristický a volitelný.

## Kontrolní pozice

Každá pozice má 32 párovaných seedů, dva světy a hloubku 16. Rozpočet
1 200 explicitních voleb se může mírně překročit dokončením poslední
trajektorie. Časy jsou mediány z jednoho procesu.

| Pozice | Všechny legální deklarace | Správně při 128 trajektoriích, výchozí / ranked | Správně při 1 200 volbách, výchozí / ranked | ms při 1 200 volbách, výchozí / ranked |
|---|---:|---:|---:|---:|
| Malý smrtící útok | 8 | 32 / 32 | 32 / 32 | 0,74 / 0,74 |
| Široký smrtící útok | 512 | 32 / 32 | 32 / 32 | 0,78 / 1,20 |
| Široká obrana proti smrtícímu útoku | 2 197 | 8 / 32 | 8 / 32 | 4,24 / 2,35 |

V široké obraně musí tři blokeři pokrýt tři různé Balothy 4/4.
Zbývajících devět útočníků udělí devět poškození a obránce s deseti
životy přežije. Při pevném cíli 1 200 voleb se medián dokončených
trajektorií změnil z 370 na 150, protože úspěšná obrana vede k delším
pokračováním než okamžitá prohra. Při stejných 128 trajektoriích naopak
trvala varianta 2,03 ms proti 1,49 ms. Volba správného řešení je měřená
u několika konkrétních stavů, seedy uvnitř jedné pozice nenahrazují
nezávislé pozice.

## Spuštění

Z kořene repozitáře.

```powershell
cmake --build --preset msvc-release --target cards_native
$root = 'Cards/benchmark_suite/leaf_value'
& .venv/Scripts/python.exe -B "$root/combat_ordering_bench.py" --seeds 32
& .venv/Scripts/python.exe -B "$root/combat_ordering_bench.py" --seeds 32 --choice-budget 1200
& .venv/Scripts/python.exe -B "$root/bench.py" matches --baseline uct-uniform --variants uct-combat-ranked --worlds 8 --depth 16 --iterations 4096 --choice-budget 6000 --seed 57110003 --seeds 11 --jobs 6 --sprt --output "$root/runs/my-combat-ranked"
& Cards/artifacts/cpp-priority-build/Release/cards_native.exe --search uct-combat-ranked --selection uct --worlds 8 --iterations 128 --depth 16
```

Nativní testy kontrolují legalitu dokončeného útoku i bloku, shodu
malého menu, blokování odlišných hrozeb ve velkém menu a obnovu stavu
po hledání.

## Celé partie

Běh `uct-combat-ranked-6000-220-final` má 110 plánovaných párů
na deseti dvojicích ANB balíků. Při cíli 6 000 simulovaných voleb
vyhrál ranked **112–105**, se dvěma remízami a jedním limitem. Párový
95% interval je **48,2–55,5 %**, SPRT hranice se nepřekročila. Průměrná
skutečná práce byla 6 155 a 6 157 voleb na hledání. Průměrný čas při
souběhu šesti partií byl 7,05 ms pro ranked a 6,52 ms pro výchozí UCT.
Výsledek dokládá lepší pokrytí v konkrétní široké obraně. Přínos v síle
napříč celými partiemi zůstává nejistý.


## Širší menu s 32 náhodnými deklaracemi

Volitelný režim `uct-combat-ranked-80` sestaví všechny kombinace více
bytostí, pokud se vejdou do 80 míst. U širšího menu nejdřív vylosuje
32 různých deklarací a pak přidá 48 nejlépe skórovaných ze zbývajících
návrhů. Krajní deklarace vstupují do hodnocení, pokud už nebyly vylosované.
Výběr je reprodukovatelný ze seedu. UCT dál používá uniformní dohrávky.

Při 1 200 simulovaných volbách oba ranked režimy vyřešily všechny tři
kontrolní pozice ve všech 32 seedech. U široké obrany dosáhl výchozí
`uct-uniform` 8/32. Medián vyhledávání ve stejné pozici byl 2,32 ms
se 64 kandidáty a 2,81 ms s 80 kandidáty.

V 220 partiích na deseti dvojicích balíků měla varianta s 80 kandidáty
102 výher a 115 proher. Tři partie dosáhly limitu tahů. Párové skóre počítané ze
108 dokončených párů bylo 46,8 % s 95% bootstrapovým intervalem
42,1–51,4 %. Souhrn používá totožný cíl 6 000 simulovaných voleb
na hledání pro obě strany.

```powershell
$root = 'Cards/benchmark_suite/leaf_value'
& Cards/artifacts/cpp-priority-build/Release/cards_native.exe --search uct-combat-ranked-80 --selection uct --worlds 8 --iterations 128 --depth 16
& .venv/Scripts/python.exe -B "$root/combat_ordering_bench.py" --seeds 32 --choice-budget 1200
& .venv/Scripts/python.exe -B "$root/bench.py" matches --baseline uct-combat-ranked --variants uct-combat-ranked-80 --worlds 8 --depth 16 --iterations 4096 --choice-budget 6000 --seed 57210003 --seeds 11 --jobs 6 --sprt --output "$root/runs/uct-combat-ranked80-6000-220"
```
