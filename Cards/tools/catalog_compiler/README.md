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

The unique `legacy.json` authoring batch (under `catalog_batches`, including
either `catalog_batches/set_catalogs` or `catalog_batches/set_batches`,
 or under `tools/set_batches` or `tools/set_catalogs`)
contains the first 113 installed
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
$LegacyDefinitions = python -B -c "import sys; sys.path.insert(0, 'Cards/tools'); from catalog_compiler.paths import legacy_definitions_path; print(legacy_definitions_path('Cards/tools'))"
if ($LASTEXITCODE -ne 0) { throw "Legacy batch not found or ambiguous." }
python -B Cards/tools/legacy_catalog.py --definitions $LegacyDefinitions --output $Run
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

## C42: reuse selectors, event subscriptions and primitive operations

The schema-9 decoder accepts equivalent explicit bindings and event-filter
spellings only where the existing rules encode the same behavior. For example,
unconditional tap-only `ADD_MANA` activations become independent native mana
alternatives (one color per tap, not a simultaneous multicolor payment).
Additional costs, restrictions, conditions and conflicting filters are not
discarded. `ARTIFACT_CREATURE` gets the existing creature + artifact flags.

The full-catalog projection now accepts fixed, mandatory single-target
creature entry triggers, controller self-mill, existing noncreature-cast and
combat-player-damage trigger subscriptions, and explicit land scry. Generic
permanent destruction, exile and bounce use the existing battlefield target
and zone-movement primitives, including target revalidation. There is no
new per-card gameplay code. Unrepresented tactical concepts (e.g. Scry and
combat-event specifics) retain an explicit unknown projection; the existing
neural widths and card identity prefix are unchanged.

Run the same validation script to screen all three draft sets, deduplicate
reprints, verify the original 113 definitions, stage all five native files,
and run the additional C42 action/trigger tests. The selected definitions
remain candidates for authored-rule review: this is not an Oracle fidelity
audit. Planeswalkers, dynamic token identities, new keywords, complicated
conditions, alternative/restricted mana costs, and unsupported choices
remain outside this increment. Do not copy partial generated tables into
the live catalog.

## C43: link reusable token definitions

A `CREATE_TOKENS` operand identifies a token definition, not an operation
variant. Schema 9 native batches may include a fixed creature token with
`token: true`, `mana: "{0}"`, one explicit `token_color`, power, toughness,
subtypes and supported keywords. The creator may reference its ID even
before the definition appears in the batch; missing or non-token references
fail linking. The legacy GOBLIN/SPIRIT/CAT IDs retain their old meanings.

`Cards/tools/catalog_batches/tokens.json` contains shared token definitions
and explicit authoring aliases derived from the submitted token rows.
Set screening links only the dependencies required by accepted cards,
marks token declarations auxiliary, and deduplicates them across sets.
Source-local shorthand resolves to the exact declared shape (e.g. the plain
Cat and lifelink Cat are distinct). No token receives a casting recipe or
deck membership. Tokens with triggered keywords use the existing native
keyword subscription and the corresponding neural projection. Constant
single-color creature tokens are supported; artifact tokens, multicolor
tokens, varying stats and explicit token abilities remain blocked. The
existing runtime creates the referenced CardKind through its normal token,
zone-entry, replacement and undo protocol.

### C44 — parameterized player commands

Fixed-amount `DRAW`, `GAIN_LIFE`, `LOSE_LIFE` and `MILL` all use the same
native player selector. An explicit `recipient` chooses `CONTROLLER`,
`OPPONENT` (also `OPPONENTS` or `EACH_OPPONENT` in the two-player engine),
`TARGET_PLAYER` (or `TARGET` with a `PLAYER` binding), `ALL_PLAYERS`
(also `EACH_PLAYER`), or `ACTIVE_PLAYER`. Only the bound-player receiver
consumes the selected target. A bare player-targeted `DRAW` retains its
legacy behavior; otherwise an omitted receiver means controller. Declared
targets that no operation consumes are rejected. `target: "OPPONENT"`
is a shorthand for a player target with opposing relation.

For example, an original fixed spell program can be expressed as:

```json
{"target":"PLAYER","commands":[{"op":"MILL","recipient":"TARGET_PLAYER","amount":2},{"op":"DRAW","recipient":"CONTROLLER","amount":1}]}
```

All-player execution starts with the active player. Life loss is not
damage; life gain and draw use the existing event/replacement paths.
Life-gain triggers, selected entry effects and non-suspending activations
use the same dispatcher. An untargeted controller token command can be
combined with a targeted spell command; normal target legality still
determines whether the whole spell resolves. Dynamic amounts, additional
target slots and effect result bindings remain rejected rather than ignored.
The unchanged neural ABI represents unavailable selector/operation
categories with explicit unknown markers; it does not conflate opponent
effects with controller draw or life gain.

The validation script stages the real selection in `selected/` and adds
five original regression-only definitions to the separate `fixture/`
catalog for native tests. Never install tables from `fixture/`.

### C45 — event subjects, reusable filters and damage

The native event subscriptions now additionally support `SPELL_CAST`,
`LAND_ENTERS` and `BEGIN_COMBAT`. The latter runs at the actual beginning
of the combat phase, before declaring attackers. The existing
`OTHER_CREATURE_ENTERS` subscription also uses the general event-object
filter. All are normal queued triggers, not special card actions. A
filter can choose the event object's controller relative to the source,
the active-player relation, included/excluded kinds (any included kind
matches), a single included/excluded subtype, and (on creature entry)
minimum power. Entry filters can require a nontoken object. These
conditions are tested on the event, not re-tested against a later object.
The existing own-controller and legacy noncreature-cast subscriptions
remain compatible.

Example original trigger fragment:

```json
{"event":"SPELL_CAST","filter":{"controller":"OWN","kinds":["INSTANT","SORCERY"]},"program":{"commands":[{"op":"DAMAGE","recipient":"OPPONENT","amount":2}]}}
```

Fixed direct-player damage reuses the C44 recipient selector and the
native damage/replacement path; it is not life loss and does not create
a selected target. Simultaneous all-player damage and explicit damage
with a sacrifice cost remain blocked. Source keyword facts use the
existing trigger snapshot fallback if the source incarnation has left;
this is not a general last-known-information upgrade. Selected single
targets and optional non-event-bound resolution reuse the existing
trigger target and optional-choice machinery, including target
revalidation. Optional multi-instruction authoring shorthand, complex
intervening-if conditions, and new dynamic object bindings remain
unsupported. New events and qualifiers not expressible in the frozen
neural representation use its existing unknown markers.

The validation script adds five original C45 probes to the five C44
fixtures only in the scratch fixture catalog. The real selection remains
separate. As before, admission is not verification of official card
behavior or installation.

### C46 — shared conditions and live-state counts

Schema-9 trigger headers can specify an intervening-if `condition`.
Commands and modes use the same immutable `RulePredicate` tree.
The trigger condition is evaluated at capture and again at resolution;
a false command condition skips that command, not the whole program.
The existing ALL, ANY, NEGATE and comparison predicates compose with
the new live-state fields CONTROLLER_TURN and OPPONENT_LOST_LIFE.
A new COUNT query supports battlefield or graveyard, controller/owner
relation, included type union, literal subtype, battlefield minimum
power and positive +1/+1 counter presence. A trigger count may exclude
its own source incarnation. The shorthand `controls` and
`graveyard_count` are normalized into the same query.

```json
{"op":"COUNT","zone":"BATTLEFIELD","relation":"OWN","filter":{"kind":"CREATURE","minimum_power":4,"exclude_source":true},"comparison":"AT_LEAST","value":1}
```

The existing life-loss history bit is maintained only when a definition
uses it (or the preexisting copy/history features require it). The
native model dimensions and original identities are unchanged.
Conditional production has an explicit unknown tactical requirement;
it is not projected as unconditional draw or damage. Count queries
have no visibility into unrepresented counters or unsupported zones.
The existing death observation uses pre-move battlefield facts.
Three original fixtures exercise capture-time/resolution-time checks,
compound conditions, graveyard counting and undo.

### C47 — shared target type filters, counter groups and taps

A target can be restricted by a type union (`kind`, `kinds`, or
`any_kinds`) and excluded types (`excluded_kinds`), evaluated both
in the legal-action menu and at resolution. The selector uses current
battlefield types and printed stack/graveyard types. Graveyard
relations refer to card ownership. The same native object type
function is used by C45 event filters, C46 count queries, and C47
target filters. A creature characteristic filter can still constrain
a creature target independently. No unimplemented planeswalker,
battle, dynamic-type, or other unknown filter is silently removed.

```json
{"target":"PERMANENT","target_filter":{"excluded_kinds":["LAND"]},"commands":[{"op":"MOVE_TARGET","destination":"HAND","recipient":"OWNER"}]}
```

`MOVE_TARGET` to owner's hand and simple exile normalize into the
existing zone-movement primitive. Return-to-hand supports a selected
graveyard card. `TAP` and `UNTAP` support one battlefield target or
the source of an ability; `TAP_GROUP`, `UNTAP_GROUP`, and
`COUNTER_GROUP` share the existing creature query and group executor.
`ADD_COUNTERS` to a declared creature group maps to COUNTER_GROUP;
single-recipient, group and legacy counter/untap operations now share
one checked +1/+1 counter write. The neural projection reuses the
existing type, counter, tap and zone-move categories and uses unknown
markers for unsupported qualifiers. Other counter kinds and complex
target bindings remain blocked.

The six original C47 fixtures extend the scratch-only regression
catalog, not the playable set selection.

### C48 — shared library choices and fixed discard

`SURVEIL` uses the existing library partition/order machinery: keep
cards on top in the selected order, then move the rejected cards in
one batch to the graveyard via the ordinary zone transitions. It
supports a fixed count in a spell program or a standalone trigger.
The existing scry menu is not changed. New decision and action enum
values are appended, not substituted for old ones; the new choices
project to the existing library-decision neural categories with an
explicit unknown semantic marker. Schema 9 feature widths are frozen.

```json
{"commands":[{"op":"SURVEIL","amount":2},{"op":"DRAW","amount":1}]}
```

A fixed `DISCARD` spell command takes CONTROLLER (default) or OPPONENT.
The affected player chooses the cards through the same suspended
decision mechanism as the existing forced discard, then the remaining
spell program resumes. An empty hand or exhausted count completes the
command. The earlier FORCE_DISCARD opponent meaning is unchanged.
`SHUFFLE_LIBRARY` supports the controller and reuses the native
journaled random shuffle. Targeted discard, variable choices,
arbitrary library search and multicommand suspended trigger programs
are not silently admitted.

Five original C48 regression definitions extend the scratch-only
fixture set to twenty-four. They exercise library order, zone moves,
choice ownership, continuation, snapshot and undo. The real selected
definitions and all five staged catalogs remain separate; this is
not an installation or a card-by-card rules certification.

### C49 — continuous stat recipients and stable predicates

Fixed POWER and TOUGHNESS additions in `modifiers` lists and fixed
negative generic MANA_COST adjustments normalize into the existing
static-rule table. Friendly, other friendly, opposing, all and all
other creature recipients use the same battlefield query. A union of
literal subtypes is evaluated as one membership test, not one buff per
matching subtype. Single-subtype spell reductions may apply to any
spell of that subtype, not only creatures. Other modifiers, dynamic
stat amounts and unknown restrictions are rejected.

```json
{"recipient":"FRIENDLY_CREATURES","filter":{"any_subtypes":["CAT","DOG"]},"modifiers":[{"stat":"POWER","amount":1},{"stat":"TOUGHNESS","amount":1}]}
```

Static rules may use C46 live predicates relative to their source's
controller. Count queries with minimum power or any target-dependent
predicate are rejected to prevent circular characteristic evaluation.
The fixed legacy self-stat and characteristic-defining rules remain
unchanged. The native statistics/continuous-state checks use the
same source classification and derived indexes, including cross-controller
contributions only when such a source exists. Condition and union
details are represented by explicit unknown semantic markers with
supporting operands; the fixed model widths are unchanged.

Four original C49 regression definitions join the scratch fixture
catalog. Static keyword-grant and removal layers, base-stat setting,
attachment effects, dynamic subtype and dynamic stat amounts remain
explicitly unsupported by this extension.

### C50 — catalog capacity and retraining

The 336-wide **semantic feature vector is shared** by definitions and
abilities; it is not an index into a 336-card roster. Only the experimental
identity-only ablation uses that vector as a one-hot card ID. Its native
loader already refuses catalogs with more than 336 definitions. The
semantic policy/value model supports larger catalogs without resizing
its tensors. Schema-9 authored definitions, native model file formats
CARDPV09/CARDPV10 (factorized feature schema 5), the existing 48 neural
subtype columns and native card IDs remain unchanged. Actual neural subtype
projection is still lossy, and a retraining run does not by itself add
missing subtype information.

The full staging report now distinguishes the two model families:
`semantic_input_width`, `identity_only_supported`,
`identity_only_overflow`, `catalog_model_families` and the native ID
storage bound. The older identity-capacity fields are retained for
consumers but pertain only to the identity-only experiment. The 65,535
bound is a storage guard, not a claim that the engine is tested at that
many definitions. The live match's physical card-slot capacity is a
separate limit.

To stage a catalog for semantic training, use the normal
`stage_native_catalog.py --definitions ... --output ...` command.
`--model-family identity_only` fails before publishing an incompatible
catalog. Archive the real selected stage's `summary.json`, reviewed
definitions and five generated tables with training data and checkpoints.
`catalog_fingerprint_sha256` hashes the five normalized table digests,
so changed rule or semantic contents can be detected even when tensor
dimensions do not change. Use the same catalog fingerprint throughout
a self-play/training/evaluation experiment; existing training scripts
do not automatically enforce this new report field. Do not mix replay
shards silently across changed catalogs.

`validate_native_catalog.ps1` now builds a disposable 1,024-definition
fixture using `stage_catalog_capacity.py`. In addition to the prior
primitive regressions the capacity probe checks high-ID draws/hand and
cast menus, an entry trigger, token creation, snapshots, undo, dynamic
deck profile construction, public dense feature export and finite
native inference for deterministic test-weight CARDPV09 and CARDPV10
semantic models. The identity-only model must refuse to load. This is
a compatibility test, not a policy-quality benchmark. The synthetic
fixture is never a playable installation candidate or a training pool.

C50 is a capacity/compatibility checkpoint: it does not claim that all
draft cards now have complete mechanics. Continue to extend the
shared rules primitives and screen the authored definitions fail-closed.
Only review and install the real `selected/generated` tables together.

### C51 — reuse permanent, attachment and cost recipes

The native static source index now supplies independent continuous
keyword grants using the existing recipient and controller-relative
predicate evaluation. A single rule may contribute both stat deltas
and keywords. For example, a schema-9 continuous modifier can use
`{"recipient":"FRIENDLY_CREATURES","filter":{"subtype":"CAT"},"modifiers":[{"stat":"KEYWORDS","add":["trample"]}]}`.
Self conditions can compare source counters or the live attacking bit.
A cyclic derived-keyword filter, triggered keyword grant (including
prowess), keyword removal, scaled grant or complex layer dependency
remains rejected. This is not a general layer-6 evaluator.

Fixed creature Auras use the already implemented attachment machinery.
The decoder normalizes complete, unambiguous attached modifier
descriptions (including an entry tap of the attached creature), but
refuses unsupported/conflicting operands. Noncreature permanents,
ordinary sacrifice costs and entry triggers now share the compositional
neural recipes rather than being refused merely because the older
projection lacked a matching creature template. The semantic and tactical
vocabulary is still deliberately lossy; requirements that do not fit
the frozen dimensions are marked explicitly, never treated as exact.
No Python gameplay checkout is required.

The validator passes `--prior-order Cards/tools/catalog_batches/selected_id_order.json`
when merging all three sets. It preserves the relative C50 candidate
order and appends C51 identities; the 113 installed IDs remain fixed.
Missing previously staged identities are flagged in the full-set
validation. Selecting a subset can yield different IDs until a catalog
has been installed; use the installed baseline and its fingerprint for
subsequent expansions. A set reprint shares one identity.

The C51 local corpus screen admitted 161 FDN, 26 BLB and 33 TDM entries:
208 unique new non-token definitions and 10 new token dependencies.
With the existing 113 definitions this stages 331 total (318 non-token,
13 token). The C50 candidate order is an exact prefix. Continue to
review the authored mechanics, run the full validator and install the
real selected tables together; no synthetic capacity fixtures should
enter the actual pool or training data. The live catalog is unchanged
by this patch.

### C52 — payment products and reusable turn history / activation programs

Schema 9 now expands bounded fixed-price hybrid mana, e.g.
`{W/U}{W/U}` (WW, WU, UU) and `{2/W}` (two generic or one white).
The first form preserves printed mana value; the printed color set is the
union of the symbols, not the colors actually paid. Alternative prices
reuse the same effect and target recipe. Phyrexian hybrid, hybrid plus X
and arbitrary payment bonuses are not enabled by this change.

`CARD_DRAWN` uses the ordinary trigger queue and supports a controller
filter and `occurrence_this_turn` (1–1022). Each actual draw increments
its player's turn counter; replaced/skipped draws and opening hands do
not. Turn predicates support attacked, creature died, life gained or
lost, and spell cast flags. They are journaled and cleared at turn
transition. The original two life-loss bits are unchanged; additional
bits in the same snapshot word carry the new history. No snapshot
field offsets or model widths changed.

A schema-9 activation can compose fixed synchronous commands:
`{"cost":{"mana":"{W/U}","tap":true,"life":1},"timing":"SORCERY",
"program":{"target":"CREATURE","commands":[{"op":"PLUS_COUNTER","amount":1},
{"op":"TAP"},{"op":"GAIN_LIFE","amount":3,"recipient":"CONTROLLER"}]}}`.
This reuses the ordinary payment planner, activation stack entry and
command dispatcher. Tap and self-sacrifice can be paid together;
graveyard activations can exile their own source as a cost. Repeated
target-mutating operations with unsafe intermediate state changes,
suspending choices, complex costs and arbitrary last-known-information
damage are still rejected. Fixed costs not precisely represented in
the frozen tactical schema use its explicit unknown requirement.

The cumulative candidate after screening the three supplied set files
has 357 definitions (342 non-token, 15 token), compared with 331 in C51.
This includes the original 113 installed definitions and keeps all C51
candidate IDs in their original order. Semantic evaluation supports
this size; the legacy identity-only ablation cannot represent over
336 definitions and must not be used. No live generated table is
modified in this patch. Run the validator with `-BuildSelected` to build
a separate real-catalog library for training, without synthetic probes.
The fixture library is for validation only. Individual card semantics
are not verified against external text; the screen validates the
authored definitions and supported primitive compositions.

The separate selected-catalog smoke probe exercises each non-token
definition in hand, with additional battlefield/graveyard activation
menus where applicable. It scores the legal menu with a synthetic
semantic model, applies one legal source action where available, checks
the incremental hash and undoes it. All 232 new non-token identities
passed this smoke check (295 menus, 665 actions scored, 284 source
actions applied and undone). The exact same eight original identities
(95, 96, 97, 98, 101, 104, 112 and 113) failed semantic inference in
both the unmodified C51 113-definition baseline and the C52 selected
catalog; these are old missing dynamic choice recipes, not a C52
regression. The selected smoke permits only those known legacy gaps,
reports each occurrence and rejects new failures. Exclude these eight
legacy IDs from semantic training pools until their recipes are
implemented; no identities are removed or renumbered.

### C53 — intrinsic costs and entry, characteristics, event occurrence

* `cost_reductions` and `cost_modifiers` lower to immutable cast-discount rules.
  A discount is a fixed positive generic amount, optionally conditional or
  multiplied by a shared count query (battlefield, graveyard or exile). A
  battlefield creature-power sum is also supported. The same live
  `spell_cost` is used for legal action generation and actual payment;
  discounts never remove a colored requirement.
* `entry_modifiers` and `SELF_ENTERS` replacement definitions lower to
  intrinsic replacement rules, not triggers. Fixed +1/+1 counters and
  conditional tapping are applied during the existing replacement pipeline,
  before ETB notifications. Dynamic amounts, other counter types, chosen
  colors/subtypes and targets remain rejected. The current intrinsic
  replacement choice represents a card's entry instructions together; it
  does not implement independent ordering of multiple printed entry
  replacements.
* The same query supports fixed color and token membership. Static creature
  modifiers can select a union of printed colors. Multicolor creature tokens
  retain all printed colors; token identity and allocation are unchanged.
* A targeted trigger can contain one ordinary bound operation with independent
  synchronous player/token commands. No additional target selections,
  optional substeps or dependent intermediate target mutations are inferred.
  `SELF_ENTERS_OR_DIES` expands to the two existing event subscriptions.
* Spell-cast event filters can select the first or second cast per player
  each turn. The two remaining non-sign bits of the existing turn-history
  word store the second-cast flags. Exact occurrences beyond two are
  rejected; the cast occurrence passed to dispatch saturates at three.
  No snapshot width or neural feature width changes. Old mid-turn snapshots
  created before C53 do not contain historical second-cast flags.
* The semantic compiler records intrinsic conditions and costs in explicit
  unknown channels of the frozen vocabulary; the live native engine uses the
  actual rule operands. All schema dimensions remain unchanged. The former
  336-identity-only network remains incompatible with a larger catalog.
  This batch does not invent unsupported card mechanics or strip unresolved
  fields. The screened selection is a candidate based on the user's authored
  definitions, not an external rules-text correctness certification.

Run `validate_native_catalog.ps1 -BuildSelected` to validate the synthetic
capacity catalog and the real selected catalog independently. Only the
selected catalog is a potential installation candidate; never install
capacity fixtures.
