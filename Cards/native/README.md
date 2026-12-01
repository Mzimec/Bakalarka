# Nativní C++ engine

| Složka | Obsah |
| --- | --- |
| [api/](api/) | C ABI knihovny a spouštění nativních agentů a zápasů |
| [engine/](engine/) | Plochý stav hry, undo, inicializace partie, průchod tahem a zpracování priority |
| [rules/](rules/) | Definice karet, boj, placení many, efekty a nahrazování událostí |
| [ai/](ai/) | Vzorkování skrytých informací, IS-MCTS, heuristické priory a modulární agent |
| [model/](model/) | Encodery stavu a akcí, načítání vah a inference |
| [cli/](cli/) | Samostatný program a načítání balíčků |
| [generated/](generated/) | Katalogy pravidel a vlastností pro modely |
| [checks/](checks/) | Nativní testy, porovnání s Pythonem a společné testovací přípravky |
| [tools/catalog/](tools/catalog/) | Generování katalogů z Pythonových definic |
| [tools/compare/](tools/compare/) | Časová porovnání enginů a agentů |

CMake lze spustit z [kořene repozitáře](../../CMakeLists.txt) nebo přímo nad
[nativním modulem](CMakeLists.txt). Příkaz pro build, generování
katalogů a jednotlivé kontroly jsou v [průvodci C++ portem](../docs/MCTS_CPP_PORT.md).

Skripty v `checks/` a `tools/` najdou engine v [odděleném checkoutu Python reference](../docs/PROJECT_STRUCTURE.md#python-reference).
Běžné sestavení `cards_native` načítá verzované katalogy z `generated/`.
