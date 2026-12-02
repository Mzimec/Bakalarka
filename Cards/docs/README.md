# Dokumentace Cards

## Nativní C++

- [Sestavení a testy ve Windows](RUN_CONTROLS.md#sestavení-a-testy-ve-windows)
- [Hra proti IS-MCTS](RUN_CONTROLS.md#hra-proti-is-mcts)
- [Builder, autopass a příkazy konzole](RUN_CONTROLS.md#příkazy-v-konzoli)
- [Mapa zdrojů](../native/README.md)
- [Port a rozsah parity](MCTS_CPP_PORT.md)

## Základní přehled

- [Struktura projektu](PROJECT_STRUCTURE.md): složky, veřejné příkazy a vlastnictví modulů.
- [Architektura enginu](ARCHITECTURE.md): stav, generování, resolution a pravidlové subsystémy.
- [Pravidla enginu](ENGINE_RULES.md): podporovaná pravidla a jejich kontrakty.
- [Agenti](AGENTS.md): controllery, heuristiky, LLM a sdílené solvery.
- [Plán projektu](PROJECT_ROADMAP.md), [závislosti](DEPENDENCIES.md) a [AI credits](AI_CREDITS.md).

## AI a MCTS

- [Aktuální architektura AI](AI_SEARCH.md): hráčské informace, světy, strom, cache a runtime I/O.
- [Oddělený checkout Python reference](PROJECT_STRUCTURE.md#python-reference): nastavení generátorů a ověření parity.
- [Úklid AI architektury](../report/AI_ARCHITECTURE_CLEANUP_20261110.md) a [inventura všech modulů](../report/generated/AI_MODULES_20261110.md).
- [Tok simulace](../report/MCTS_SEARCH_FLOW_20261106.md): diagram, okolí náročných funkcí a životnost objektů. Časové tabulky jsou označené historické série.
- [Bezeztrátová abstrakce](../report/MCTS_EXACT_ABSTRACTION.md), [kandidáti útoku](../report/MCTS_ATTACK_CANDIDATES.md) a [ekvivalence boje](../report/MCTS_COMBAT_EQUIVALENCE.md).
- [Porovnání C++ a Pythonu](MCTS_CPP_PORT.md#c-a-python-ze-stejné-pozice). Porovnávací skripty a starší Python benchmarky jsou na větvi `python`.

## Měření a vývojové reporty

Výsledky měření, průběh experimentů a záznamy refaktorů najdete v [indexu reportů](../report/README.md).
Historické série mají vlastní [index experimentů MCTS](../report/experiments/mcts/README.md).
