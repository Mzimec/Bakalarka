# Spouštění a ovládání Cards

Větev `main` má hlavní vstup `cards_native`. Program načte balíčky,
provádí pravidla a řídí nativní agenty v jednom C++ procesu.

## Sestavení ve Windows

Z kořene repozitáře s CMake 3.20+ a Visual Studio 2022 s nástroji pro C++:

```powershell
cmake -S . -B Cards/artifacts/cpp-priority-build -G "Visual Studio 17 2022" -A x64
cmake --build Cards/artifacts/cpp-priority-build --config Release
ctest --test-dir Cards/artifacts/cpp-priority-build -C Release --output-on-failure
$cardsExe = "Cards/artifacts/cpp-priority-build/Release/cards_native.exe"
```

## Hra proti IS-MCTS

Bez `--auto` ovládáš prvního hráče výběrem čísla z nabídky. Pro automatickou
partii obou agentů přidej `--auto`. Pokud vynecháš `--decks`, hra použije
vestavěné balíčky.

```powershell
& $cardsExe --decks Cards/data/decks/arena_anb/keep-the-peace.txt Cards/data/decks/arena_anb/aerial-domination.txt --seed 2026 --search ismcts --selection heuristic_puct --worlds 4 --iterations 128 --depth 8
```

`--search modular` použije nativní heuristický agent. `--search pimc` zvolí
samostatný strom pro každý vzorkovaný svět. Formát balíčku je například
`4 Shock` na řádku, s volitelnou hlavičkou `Deck`.

## Turnaj nativních agentů

Pythonový obal v [referenčním checkoutu](PROJECT_STRUCTURE.md#python-reference)
připraví balíčky a rozpis zápasů. Oba agenty i zápasy provádí
nativní knihovna.

```powershell
$env:PYTHONPATH = $cardsReference
python -B -m game.bin.tournament --native-library Cards/artifacts/cpp-priority-build/Release/cards_priority.dll --agent1 native-modular --deck1 white --agent2 native-ismcts --deck2 blue --mcts-known-decks --rounds 3 --seed 13
```

[Port do C++](MCTS_CPP_PORT.md) popisuje nastavení turnaje, export modelů,
generátory katalogů i volitelné diferenciální testy s Pythonem. Původní
návod pro Python engine je dostupný na větvi `python`.
