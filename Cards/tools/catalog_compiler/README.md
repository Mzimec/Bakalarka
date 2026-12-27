# C35 standalone native rules compiler

Native C++ remains the gameplay engine. This package extracts the immutable
rule IR and C++ lowering implementation from the C34 reference tool, without
importing the reference gameplay package. It uses the existing schema 1–9
JSON decoder in `catalog_input.py`; unsupported operations are rejected
rather than modeled differently. The native subtype vocabulary is loaded
from the actual C++ enum (including its C++ keyword escapes). Dynamic
chosen-value placeholders cannot be used as literal subtypes.

The compiler reads the installed native ID/name tables and appends rule
declarations in the requested batch order. Existing installed rule data is
an exact text prefix of the output. The original catalogs are never modified.

## Usage (from repository root)

```powershell
python -m unittest discover -s Cards/tools -p test_stage_native_rules.py -v
$Run = "Cards/artifacts/c35"
python Cards/tools/stage_native_rules.py --definitions Cards/tools/catalog_examples/c35_native_rules.json --output "$Run/rules"
cmake -S Cards/tools/catalog_compiler/probe -B "$Run/probe-build" "-DC35_RULES_STAGE=$((Resolve-Path "$Run/rules").Path)"
cmake --build "$Run/probe-build" --config Release
ctest --test-dir "$Run/probe-build" -C Release --output-on-failure
Get-Content "$Run/rules/summary.json"
```

The example is synthetic regression data, not a playable expansion. The
separate C++ probe checks the complete staged rules header with compile-time
assertions on each fixture. Supply a fresh output directory for each run.
Repeat `--definitions` to append multiple authored batches in that order.
Optionally pass `--verify-against path/to/legacy/staged/generated` to compare
both rule files against a previous independently generated legacy stage.

## Release boundary

This compiler emits only `rule_definitions.inc` and `rule_card_order.inc`.
It is intentionally **not** a catalog installer. The existing encoder,
entity and ability-bundle tables are not regenerated and must not be mixed
with a larger rule catalog. Full catalog generation still uses
`build_catalogs.py` and a compatible legacy reference until the feature
and ability recipe emitters are migrated. The legacy lowerer is retained
temporarily for parity checking; do not extend it as a new gameplay engine.
No neural schema, subtype feature projection, runtime ABI or ID changes
are introduced by C35. This compiler accepts the fixed/X mana grammar of
the authored JSON decoder; hybrid/Phyrexian and other unsupported costs
fail closed. The C++ probe validates declarations, not runtime semantics.
