# Struktura projektu

V?tev `main` obsahuje nativn? C++ engine. Pravidla, simulace, agenti
a interaktivn? hra b??? v `cards_native`. CMake se spou?t? z ko?ene.

```text
CMakeLists.txt
Cards/
  native/
    api/             Rozhran? knihovny a ??zen? z?pas?
    engine/          Hern? stav, tahy, priorita a undo
    rules/           Katalog karet, schopnosti, boj a efekty
    ai/              IS-MCTS, PIMC a heuristick? agent
    model/           Nativn? encodery a inference
    cli/             Hra a na??t?n? bal??k?
    generated/       Verzovan? katalogy pou??van? p?i kompilaci
    checks/          Nativn? testy a voliteln? porovn?n? s Pythonem
    tools/           Generov?n? katalog? a porovn?n? engin?
  data/              Bal??ky a data karet
  docs/              N?vody a technick? dokumentace
  report/            M??en? a v?vojov? z?znamy
  artifacts/         Lok?ln? buildy a v?stupy
```

[Spu?t?n? hry](RUN_CONTROLS.md) ? [Mapa nativn?ho k?du](../native/README.md) ?
[Rozsah C++ portu](MCTS_CPP_PORT.md)

## Python reference

Python engine, jeho testy, konfigurace, tr?nov?n? a export model? jsou na
v?tvi `python`. Pro generov?n? katalog? nebo ov??en? parity lze ob? v?tve
otev??t ve dvou checkoutech. Stejn? referen?n? checkout lze pou??t i pro
Pythonov? obal nativn?ch turnaj?.

Z ko?ene `main` lze vytvo?it referen?n? checkout takto. Pokud u? checkout
v?tve `python` existuje, jeho cestu uk??e `git worktree list`.

```powershell
git worktree add --detach ../Bakalarka-python python
$cardsReference = (Resolve-Path ../Bakalarka-python/Cards).Path
```

Z?vislosti Pythonu se instaluj? podle `requirements.txt` a pro testy
encoder? podle `requirements-training.txt` z referen?n?ho adres??e
`Cards`. N?sleduj?c? p??kazy z ko?ene `main` zapnou voliteln? kontroly
s interpretem z p?ipraven?ho prost?ed?.

```powershell
$cardsPython = (Get-Command python).Source
cmake -S . -B Cards/artifacts/cpp-priority-build "-DCARDS_PYTHON_EXECUTABLE=$cardsPython" "-DCARDS_PYTHON_REFERENCE_DIR=$cardsReference"
cmake --build Cards/artifacts/cpp-priority-build --config Release
ctest --test-dir Cards/artifacts/cpp-priority-build -C Release --output-on-failure
```

Pro ru?n? spu?t?n? gener?tor? mus? Python vid?t referen?n? engine i nativn?
n?stroje z `main`. P??kazy z ko?ene repozit??e ve Windows:

```powershell
$env:PYTHONPATH = "$cardsReference;$(Resolve-Path Cards)"
python -B Cards/native/tools/catalog/generate_rule_catalog.py --check
python -B Cards/native/tools/catalog/generate_encoder_catalog.py --check
python -B Cards/native/tools/catalog/generate_entity_catalog.py --check
```

Vynech?n?m `--check` se katalogy p?egeneruj? v `Cards/native/generated`.
