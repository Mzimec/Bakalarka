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
externí volbu. Čas na deklaraci útoku či bloku se dělí mezi jednotlivé
nativní volby. Nativní search kontroluje limit mezi trajektoriemi.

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
