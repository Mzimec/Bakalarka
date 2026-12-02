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
