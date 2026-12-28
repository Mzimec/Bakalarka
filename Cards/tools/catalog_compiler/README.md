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

## C36: standalone full-catalog stage

`stage_native_catalog.py` projects a limited subset of executable schema-9 IR
into the existing native numeric action/ability recipes and independently
encodes printed card facts. It requires the checked-in native generated
catalog, not a legacy Python checkout or gameplay imports.

Supported initially: fixed-mana creatures, ordinary artifact creatures,
the tested native keyword vocabulary, or exactly one untargeted self-entry
draw-one / gain-four command. A compiled rules definition alone does not
imply support by the neural compiler. Other mechanics fail closed. Native
subtypes are retained in the rule definition; subtypes outside the frozen
48 columns have an explicit unknown category in the semantic projection,
rather than displacing existing columns.

To screen actual authored sets and validate the combined stage on Windows
(from the root of main checkout):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File Cards/tools/catalog_compiler/validate_native_catalog.ps1
```

All artifacts go into a fresh `Cards/artifacts/c36-*` directory. A screen is
only a mechanical compatibility screen, not proof of card-definition
accuracy; review all selected entries against your intended rules. It
preserves the original set drafts and selects no colliding IDs/names.
The combined stage enforces global uniqueness, declaration collision checks,
ID order and five-table alignment. It does not silently approximate unknown
rules. Cross-set membership is still handled by the set index.

The script builds a copied native tree with all five staged catalogs and
runs the existing native tests; no generated live catalog is changed.
The C36 Python tests verify exact old rows/prefixes, printed facts, trigger
recipe reuse, and conditional lifelink profiles. They do not prove every
selected draft implements its intended card behavior. Review and add
mechanic-specific native behavior tests before installing the staged set.
The schema dimensions and old card IDs remain unchanged; new cards beyond
the identity-only capacity must use the semantic evaluation modes.

## C37: explicit mana and land composition

C37 extends the same rule IR and native engine paths (no card-name-specific
runtime logic). Supported families:

- Lands with one to five distinct, unconditional, single-colored tap-for-mana
  alternatives, optionally tapped on entry and optionally the literal Gate
  subtype. At most one plain untargeted SELF_ENTERS draw or gain-life trigger.
- Nonartifact fixed-cost creatures with the same mana alternatives and no
  additional abilities/triggers or printed lifelink. The existing mana
  planner and summoning-sickness checks apply.
- No colorless mana, conditional/restricted mana, chosen colors, conditional
  entry replacements, scry-entry continuation, or mixed activations yet.

The compiler composes existing action/tactical recipes, writes a recipe for
each activation index, projects printed mana abilities and entry trigger
amounts, and appends ability-entity/backing semantic storage without
rewriting installed rows or feature widths. Gate remains a native subtype
with an explicit unknown subtype category in the frozen 48-column neural
projection. The compact legacy pooled schema still does not encode explicit
mana actions; the entity encoders do. Tapped entry is represented in printed
semantic facts; no new pooled input column is introduced. This preserves
tensor dimensions but does not establish model prediction parity or
generalization to new cards.

The same PowerShell validation script now screens each authored set and
merges matching IR definitions; ten exact cross-set reprints need only one
identity each, while the combined membership report retains both sets.
Divergent definitions fail closed. Previously screened C36 candidate order
is retained before the new C37 families. The stage and all validation
artifacts remain isolated; the original draft inputs are not edited.
The native probe checks eligible fixed-mana sources, tapped entry, gain/draw
resolution, legal menus, incremental hash and undo through the public
native interface. It runs in the scratch tree in addition to the existing
CTest suite. The authored mechanics are not independently compared against
external card text.

After review and a successful full validation, copy the five staged tables
together (never just rules) and retain the merged authored input and
membership report for reproducibility. Check the stage's baseline hashes
against the installed files before copying.

## C38: compose ordinary programs

Write a card as a sequence of typed operations, not a bespoke native handler.
The same native resolver handles spells, trigger continuations and ordinary
activation instructions, and the standalone neural compiler now projects
fixed programs directly from the validated IR. Example (synthetic fixture):

```json
{"schema_version":9,"cards":[{"id":"my_probe","name":"My Probe","kind":"INSTANT","mana":"{1}{G}","program":{"target":"CREATURE","target_relation":"OWN","commands":[{"op":"ADJUST_STATS","amount":2,"toughness":1,"duration":"UNTIL_CLEANUP"},{"op":"DRAW","amount":1}]}}]}
```

The first command consumes the target binding; the second draws for the
controller. Other fixed primitive programs include damage, destroy, counter,
zone movement, counters, group adjustment/destruction, scry, token creation,
and gain life, where the decoder and native lowerer support them. The
composed creature path supports fixed untargeted triggers, one ordinary
fixed mana/tap activation (no sacrifice), and native static modifiers,
individually or combined. No new runtime-per-card dispatch.

Screen an authored batch, inspect *all* selected and unresolved records,
then stage its selected definitions (choose a fresh output directory):

```powershell
$Run = "Cards/artifacts/my-batch"
python Cards/tools/stage_native_catalog.py --screen-set my_cards.json --output "$Run/screen"
python Cards/tools/stage_native_catalog.py --definitions "$Run/screen/selected_definitions.json" --output "$Run/stage"
Get-Content "$Run/screen/summary.json"
```

The screen distinguishes decoder, native rule lowering and neural recipe
blockers. Passing means representable, not accurate to intended card text.
The frozen entity ABI receives effect sequences, targets and operation
operands directly; some static selectors, pooled fields, event prerequisites
and tactical requirements are intentionally coarse/unknown. The stage
reports this projection explicitly. No old IDs or rows are renumbered, no
model width changes, and no new dependency on Python gameplay.
Model inference quality and complete per-card rules behavior are **not**
established by stage generation.

For the three authored sets the validation script continues to combine
reprints, stage all five tables and build/test a scratch native engine.
It now also checks compound target/controller spell resolution and compound
entry trigger resolution through priority actions, including hash and undo.

## C39: the original 113 cards as schema-9 definitions

`Cards/tools/catalog_batches/legacy.json` contains the first 113 installed
identities in their existing one-based native order, including three token
definitions. These are migrations of the installed engine's rule records,
not newly researched interpretations of card text. Each definition uses the
same typed decoder and C++ lowerer as new cards. Native runtime code, rules
tables, neural tables and feature widths are unchanged.

The legacy batch is a regression fixture and an authoring reference, **not an
append batch**. Do not feed it to the append stage: its identities are already
installed and must not be allocated again. The native rule tables remain the
installed source of truth at this milestone. The decoder now recognizes
additional existing primitives, including explicit basic lands and tokens,
event bindings and filters, optional triggers, reusable group/zone
operations, two-target programs, auras, predicate/layer programs, variable
target counts and explicit payment alternatives (fixed mana, life or a spell
effect bonus). Explicit options describe the existing compiled alternatives;
this does not add a general hybrid/Phyrexian printed-mana parser. New
primitives without verified neural projections fail closed when staging
new identities; the original identities retain the already installed
neural recipes.

Verify the authored JSON (from the main checkout, no Python gameplay
reference required):

```powershell
$Run = "Cards/artifacts/c39-legacy-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -B Cards/tools/legacy_catalog.py --definitions Cards/tools/catalog_batches/legacy.json --output $Run
if ($LASTEXITCODE -ne 0) { throw "Legacy round-trip failed." }
Get-Content "$Run/summary.json" -Raw
```

The audit compiles a C++ snapshot of the installed native definitions, decodes
the authored JSON, lowers it to separate C++ declarations, compiles those
declarations and compares serialized native fields recursively for every
original card. Subtype membership, equivalent maximum-power constraints and
an unused primary mana color are normalized. Missing/reordered identities,
unsupported definitions and different rule fields fail validation. It writes
the native reference snapshot, the verified rows and detailed results to the
fresh output directory. It does not copy or install any live catalog. Without
`--definitions`, it derives candidates from the native rules instead. CMake
and a C++20 compiler are required; GCC/Clang users can choose `--cxx g++`
to bypass CMake. This establishes rule-record equivalence, not independent
gameplay or official-rules correctness.

The full validation wrapper now includes the legacy round-trip before
screening, staging and testing the new definitions. For future mechanics,
prefer composing the existing operations and selectors; add an operation,
neural projection and behavioral test only where the existing primitives
cannot express the desired behavior.

## C40A: triggered keywords and Flash

A schema-9 creature may declare `"keywords":["prowess"]` or
`"keywords":["flash","prowess"]`, with no duplicated trigger definition.
The immutable native keyword registry maps Prowess to the already-existing
noncreature-cast event and self-stat modification. Flash uses the existing
instant-speed casting flag; it is not a new game event or an activation.
The registry reserves a separate range of trigger IDs (24–31); the existing
printed and aura-granted trigger IDs are unchanged.

Prowess instances are evaluated on each relevant cast, using the existing
ordered characteristic layers. For example, a layer program with
`{"layer":"KEYWORD","grant":["prowess"]}` grants an instance, and
`{"layer":"KEYWORD","remove":["prowess"]}` removes all earlier instances.
Two independent grants trigger twice; a grant after suppression is a fresh
ability. Triggers already captured by the event resolve independently of
subsequent suppression or keyword removal, and source revision prevents
buffing a new zone incarnation. The current schema intentionally rejects
ordinary direct `GRANT_KEYWORD` commands for Prowess (the bitset alone would
collapse multiple instances); author a keyword-layer program instead.
Keyword-layer spells are currently rules-only until their neural projection
is supported. Prowess tokens require supported token catalog entries.

Neural generation projects the native intrinsic ability into the same
printed semantic, ability and stack bundles as other trigger programs;
it does not duplicate that ability in runtime rules. The noncreature-cast
predicate and keyword names absent from the frozen vocabulary retain
explicit unknown-category markers; live aggregate trigger/unknown-keyword
counts reflect grants and removal. Trigger tactical prerequisites remain
unknown rather than guessed. The Flash spell reuses the creature cast
recipe and marks instant-speed availability using the existing semantic
timing field; its printed keyword is an explicit unknown category. The
existing generic creature cast projection does not always distinguish the
timing restriction, so the model need not distinguish Flash by that field
alone. This does not add neural columns, change model dimensions, modify old IDs or
change the public PositionImage ABI. A model trained before this milestone
may not have learned the new mechanics.

The full validation wrapper now includes the keyword probe: actor-relative
cast events, flash legality, independent triggered ability resolution,
duplicate grants, suppression and regrant, snapshot round-trip, source
revision, countered spells, cleanup and undo. The original C39 audit remains
the first compatibility gate.

Mobilize intentionally remains blocked: correctly creating attacking tokens
is not sufficient. The next extension needs a journaled delayed-trigger
record per created batch, retaining member slot revisions, creation
controller, and a one-shot next-end-step schedule even if the source leaves.
It must place one delayed trigger on the stack, then sacrifice only bound
members still controlled by its controller, with normal replacement/death
handling and snapshot/replay support. Do not emulate this using a general
end-step trigger on the source or a per-token global sacrifice flag.


## C41: complete corpus decoder diagnostics

Run a read-only audit with no C++ build or legacy checkout:

```powershell
$Run = "Cards/artifacts/c41-audit-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -B Cards/tools/audit_native_catalog.py --output $Run
```

By default the command reads FDN, BLB and TDM; supply repeated
`--set LABEL=PATH` arguments to inspect other authored sets. The audit
runs the same strict decoder, native rules lowerer and neural recipe
classifier independently on every row (including installed identities,
duplicates and auxiliary definitions). Every row remains in `records.json`.
No source is rewritten; a successful audit does not mean every card passed.

A second pass inventories the original tree and calls the existing program,
command, static modifier, predicate, trigger header/event and mana decoders
independently in their available context. Thus a rejected top-level
supertype or unsupported trigger event does not hide all of its sibling
programs and commands. An unclassified program context is explicitly
recorded; its commands are isolated syntax/operand probes, not gameplay
validation. A passed command is not evidence that the encompassing program
has a valid target, role, cost, event or binding. All issue-family counts
distinguish occurrences from affected **set records**, not unique cards;
cross-set reprints intentionally remain separate.

`summary.json` contains strict outcomes, identities, component counts,
ranked blocker families, detailed first-error groups and raw feature
inventory. `records.json` retains source set, row index, exact diagnostics,
all observed features and independent probe results for each row.
These are planning artifacts, never executable definitions or installation
lists. The normal screen/merge/stage pipeline retains all admission and
identity/feature-ABI checks. The full validation wrapper now records the
corpus audit in the same run directory before staging and native tests.

Use the report to choose shared extensions rather than patching individual
card names. It is not a rules oracle, a substitute for behavioral tests,
nor an assertion that all blocked operations require new runtime code.
Some are syntax variants, operand/target restrictions or unsupported
combinations of already-existing primitives. Unknown semantics are never
removed to force a card into the playable catalog.
