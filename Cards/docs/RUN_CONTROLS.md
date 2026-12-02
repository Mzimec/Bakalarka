# Spouštění a ovládání Cards

Větev `main` má hlavní vstup `cards_native`. Program načte balíčky,
provádí pravidla a řídí nativní agenty v jednom C++ procesu.

## Sestavení a testy ve Windows

Pro generátor Visual Studio 2022 potřebuješ CMake 3.21+, kompilátor C++20
a Windows SDK.
Příkazy spusť z kořene repozitáře, vedle `CMakeLists.txt`.

```powershell
cmake --preset msvc-x64
cmake --build --preset msvc-release
```

První příkaz vytvoří konfiguraci CMake. Po změně zdrojů stačí znovu
spustit build. V `Release` najdeš `cards_native.exe` i jeho knihovnu
`cards_priority.dll`. Pokud přenášíš sestavený program, ponech je vedle sebe.

Pokud v checkoutu nemáš `CMakePresets.json`, použij ruční konfiguraci.

```powershell
cmake -S . -B Cards/artifacts/cpp-priority-build -G "Visual Studio 17 2022" -A x64
cmake --build Cards/artifacts/cpp-priority-build --config Release
```

Rychlá sada ověří engine, příkazy konzole a automatickou demo partii.
Pro všechny nakonfigurované testy vynech `-R`. Volitelné srovnání s Pythonem
vyžaduje referenční pracovní kopii a její závislosti. [Nastavení Python reference](PROJECT_STRUCTURE.md#python-reference)

```powershell
ctest --test-dir Cards/artifacts/cpp-priority-build -C Release -R '^(cards_priority_test|cards_console_test|cards_native_demo)$' --output-on-failure
```

### Konfigurace editoru

Pro IntelliSense ve VS Code je určen preset `msvc-intellisense`. Spusť ho
z kořene v terminálu s aktivním prostředím MSVC pro x64 a s dostupným
příkazem `ninja`.

```powershell
cmake --preset msvc-intellisense
```

Preset zapíše `Cards/artifacts/intellisense-build/compile_commands.json`,
který čte konfigurace C/C++ rozšíření. Když CMake při buildu hlásí
`No cache found`, nejprve spusť `cmake --preset msvc-x64` pro Release
build a poté zopakuj `cmake --build --preset msvc-release`.

## Hra proti IS-MCTS

Z kořene spusť jednu z následujících variant. První používá vestavěné
balíčky. Ve druhé patří první soubor tobě a druhý soupeři.

```powershell
& .\Cards\artifacts\cpp-priority-build\Release\cards_native.exe --search ismcts
& .\Cards\artifacts\cpp-priority-build\Release\cards_native.exe --search ismcts --decks Cards/data/decks/arena_anb/keep-the-peace.txt Cards/data/decks/arena_anb/aerial-domination.txt --seed 2026 --selection heuristic_puct --worlds 4 --iterations 128 --depth 8
```

Pokud už jsi v adresáři `Cards`, použij kratší cesty.

```powershell
& .\artifacts\cpp-priority-build\Release\cards_native.exe --search ismcts --decks data/decks/arena_anb/keep-the-peace.txt data/decks/arena_anb/aerial-domination.txt
```

Seznam balíčku má na každém řádku počet a název karty, například `4 Shock`.
Podporuje volitelnou hlavičku `Deck`. Karty musí existovat v nativním
katalogu. Každý balíček musí mít nejméně 60 karet, oba dohromady nejvýš
256. Limit čtyř kopií na balíček platí pro karty, které katalog nevede
jako země.

| Volba | Význam |
| --- | --- |
| `--search ismcts\|pimc\|modular` | Zvolí IS-MCTS, samostatné stromy vzorkovaných světů nebo heuristického agenta. Výchozí agent je IS-MCTS. |
| `--worlds 4 --iterations 128 --depth 8` | Výchozí rozpočet vyhledávání na jedno rozhodnutí. `--iterations` je celkem přes všechny světy. `--settlement-steps` dovolí dokončit rozběhnutou sekvenci nad základní hloubku. |
| `--selection uct\|puct\|heuristic_puct\|neural_puct` | Volí UCT, uniformní PUCT, heuristické priory nebo naučený model. Výchozí je UCT. `neural_puct` vyžaduje vzorkované IS-MCTS a `--model SOUBOR`. |
| `--seed N`, `--starting-player 1\|2` | Nastaví seed hry nebo přímo určí, kdo začíná. Člověk ovládá hráče 1. |
| `--max-turns N`, `--max-decisions N` | Omezí počet tahů nebo rozhodnutí každého hráče. |
| `--no-autopass` | Vypne automatické předávání priority od začátku interaktivní hry. |

`--search ismcts-flat` zkouší celou deklaraci útočníků, blokujících nebo
vícekrokové cílení jako jednu hranu stromu. Nad 256 plány používá dílčí
volby. `--search ismcts-widening` ponechává dílčí volby a postupně otevírá
nejvýše `ceil(4 * sqrt(visits + 1))` kandidátů na uzel. `--search ismcts-flat-widening`
kombinuje obě změny. U kouzel se dvěma nezávislými cíli, například Rabid Bite,
engine drží oba seznamy cílů a dvojice vytváří až při rozšiřování prefixu.
Úplný výpis kořene nadále zahrnuje i nenavštívené akce. Složené flat plány
boje a vícekrokového cílení zatím používají původní generátor. Tyto tři
režimy v konzoli podporují UCT, uniformní PUCT a heuristický PUCT.

`--search ismcts-target-symmetry` a `--search ismcts-widening-target-symmetry`
zkoušejí slučovat zaměnitelné cíle pro přímé zranění typu Shock a dvojice
typu Rabid Bite. Search v hlavní fázi s prázdným stackem ponechá po jednom
zástupci za skupinu tvorů se shodnou definicí a stavem. Aktivní vazby,
například aura nebo vrstva efektu, slučování vypnou. Režimy podporují UCT
a PUCT bez neuronového modelu.

Pro rychlou automatickou partii přidej `--auto`. Obě místa obsadí vybraný
typ agenta.

```powershell
& .\Cards\artifacts\cpp-priority-build\Release\cards_native.exe --auto --search modular
```

### Příkazy v konzoli

`Commands now` vypisuje příkazy dostupné v aktuálním rozhodnutí.
Karty vybíráš podle `#ID` vypsaného u jejich názvu. Při shodě více jmen
použij ID. Cílem může být také `self` nebo `opponent`.

| Příkaz | Co dělá |
| --- | --- |
| `start self`, `start opponent`, `keep`, `mulligan`, `bottom #12` | Řídí výběr začínajícího hráče, úvodní ruku a karty na spodek knihovny. |
| `play`, `activate` | Otevře builder a nabídne jen karty a volby dostupné v aktuálním rozhodnutí. |
| `play #12 opponent` | Předvybere kartu a cíl. Fungují také názvy v uvozovkách, například `play "Shock" opponent`. |
| `confirm`, `back`, `cancel` | Potvrdí akci, vrátí se k předchozí volbě nebo zahodí rozpracovanou akci. |
| `tap #12` | Vybere ruční aktivaci zdroje many. Při placení kouzel engine umí tapnout zdroje automaticky. |
| `attack`, `block #7`, `assign 2` | Rozhoduje o právě nabízeném útočníkovi, blokaři nebo přidělení zranění. |
| `attack #12 #20`, `attack all`, `attack none` | Navrhne celý zbytek deklarace útočníků a požádá o potvrzení. |
| `block #12:#7 #20:#8`, `block none` | Navrhne celý zbytek bloku jako dvojice blokař–útočník. Engine ověří i povinné bloky. |
| `scry top #8 bottom #3 #4` | Seřadí všechny prohlížené karty. Obě skupiny jsou uvedené v požadovaném pořadí a mohou být prázdné. |
| `target`, `order`, `replace`, `accept`, `decline` | Vybere cíl, pořadí zpracování nebo způsob použití efektu, když o tom engine požádá. |
| `status`, `hand`, `stack`, `combat`, `graveyard`, `exile` | Zobrazí příslušnou část pozice tvým pohledem. |
| `inspect #12`, `help` | Zobrazí podrobnosti viditelné karty nebo dostupné příkazy. |
| `pass` nebo Enter | Předá prioritu nebo přeskočí právě nabízenou volitelnou deklaraci. |
| `autopass on`, `autopass off` | Přepne automatické předávání priority. `autopass` ukáže aktuální nastavení. |
| `concede`, `quit` | Nabídne potvrzení vzdání nebo ukončí sezení. |

Builder nejprve zúží legální akce podle zvolené karty a postupně si
vyžádá potřebnou schopnost, režim, cíle a platbu. Jednoznačné hodnoty
doplní sám. I u kouzel s postupnou volbou cílů a hromadných deklarací
se provede celý výběr až po potvrzení. Inspekci a přehled stavu můžeš
použít i uprostřed builderu. Bojiště ukazuje vyhodnocenou sílu, odolnost
a další aktuální vlastnosti. Ruka soupeře a jeho soukromé volby zůstávají
skryté.

Autopass je při startu zapnutý. Pokud můžeš jen předat prioritu, vzdát se
nebo běžně získat manu při prázdném zásobníku, priorita se předá sama.
Při neprázdném zásobníku zastaví i kvůli dostupnému ručnímu získání many.
Kouzla, netriviální aktivace, volitelná rozhodnutí a skutečné volby v boji
čekají na vstup. Povinná rozhodnutí s jediným legálním výsledkem pokračují
automaticky. Pro ruční průchod prioritou už od začátku přidej `--no-autopass`.

### Krátká zkouška v konzoli

Z kořene spusť vestavěné balíčky s pevně určeným začínajícím hráčem.

```powershell
& .\Cards\artifacts\cpp-priority-build\Release\cards_native.exe --search ismcts --seed 42 --starting-player 1
```

Na herních promptech zadej tyto příkazy. Po druhém potvrzení uvidíš
Shock na zásobníku s cílem na soupeře.

```text
keep
play #11
confirm
autopass off
play #36 opponent
confirm
stack
quit
```

## Turnaj nativních agentů

Pythonový obal připraví balíčky a rozpis zápasů. Oba agenty i zápasy
provádí nativní knihovna. Příkaz spusť z kořene `main` po nastavení
`$cardsReference` na adresář `Cards` na větvi `python`. [Nastavení Python reference](PROJECT_STRUCTURE.md#python-reference)

```powershell
$env:PYTHONPATH = $cardsReference
python -B -m game.bin.tournament --native-library Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --agent1 native-modular --deck1 white --agent2 native-ismcts --deck2 blue --mcts-known-decks --rounds 3 --seed 13
```

[Port do C++](MCTS_CPP_PORT.md) popisuje nastavení turnaje, export modelů,
generátory katalogů i volitelné diferenciální testy s Pythonem. Původní
návod pro Python engine je dostupný na větvi `python`.
