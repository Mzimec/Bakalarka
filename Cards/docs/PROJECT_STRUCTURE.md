# Struktura projektu

Větev `main` obsahuje nativní C++ engine. Pravidla, simulace, agenti
a interaktivní hra běží v `cards_native`. CMake se spouští z kořene.

```text
CMakeLists.txt
CMakePresets.json    Windows presety pro nativní build a IntelliSense
Cards/
  native/
    api/             Rozhraní knihovny a řízení zápasů
    engine/          Herní stav, tahy, priorita a undo
    rules/           Katalog karet, schopnosti, boj a efekty
    ai/              IS-MCTS, PIMC a heuristický agent
    model/           Nativní encodery a inference
    cli/             Hra, builder příkazů, autopass, zobrazení a načítání balíčků
    generated/       Verzované katalogy používané při kompilaci
    checks/          Nativní C++ testy pravidel, search a konzole
  data/              Balíčky a data karet
  docs/              Návody a technická dokumentace
  report/            Měření a vývojové záznamy
  artifacts/         Lokální buildy a výstupy
```

[Spuštění hry](RUN_CONTROLS.md) · [Mapa nativního kódu](../native/README.md) ·
[Rozsah C++ portu](MCTS_CPP_PORT.md)

## Python reference

Na větvi `python` jsou engine, trénování, export modelů a také skripty v
`Cards/native/checks` a `Cards/native/tools`. Ty porovnávají oba enginy
a vytvářejí katalogy, které zůstávají verzované na `main`.

Z kořene `main` lze vytvořit referenční checkout takto. Pokud už checkout
větve `python` existuje, jeho cestu ukáže `git worktree list`.

```powershell
git worktree add --detach ../Bakalarka-python python
$cardsReference = (Resolve-Path ../Bakalarka-python/Cards).Path
```

V aktivním Python prostředí nainstaluj závislosti z referenčního
adresáře `Cards`. Soubor `requirements-training.txt` zahrnuje také
základní závislosti a přidává NumPy pro testy encoderů a inference.
Následující příkazy z kořene `main` zapnou volitelné kontroly s tímto
interpretem.

```powershell
python -m pip install -r "$cardsReference/requirements-training.txt"
$cardsPython = (Get-Command python).Source
cmake --preset msvc-x64 "-DCARDS_PYTHON_EXECUTABLE=$cardsPython" "-DCARDS_PYTHON_REFERENCE_DIR=$cardsReference"
cmake --build --preset msvc-release
ctest --test-dir Cards/artifacts/cpp-priority-build -C Release --output-on-failure
```

Pro ruční spouštění z kořene `main` nastav cestu k Pythonovým modulům
a cestu k nativnímu katalogu.

```powershell
$env:PYTHONPATH = $cardsReference
$env:CARDS_NATIVE_DIR = (Resolve-Path Cards/native).Path
python -B -m native.tools.catalog.generate_rule_catalog --check
python -B -m native.tools.catalog.generate_encoder_catalog --check
python -B -m native.tools.catalog.generate_entity_catalog --check
```

Vynecháním `--check` se katalogy přegenerují v `Cards/native/generated`.
