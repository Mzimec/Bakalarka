# Authored catalog input (schema 1)

The JSON overlay is a separate source of truth for authored definitions. It is
installed only inside the isolated Python reference compiler process; the
reference worktree and live native catalogs are not modified.

Run the synthetic smoke batch:

```powershell
python Cards/tools/build_catalogs.py `
    --reference ../Bakalarka-python/Cards `
    --definitions Cards/tools/catalog_examples/probe.json `
    --output Cards/artifacts/catalog-02-probe
```

The example is only a compiler test, not a production catalog. Inspect
`summary.json` in the output directory and review the staged generated files.
A successful catalog compile is not a proof of runtime rule correctness or
model compatibility. Native build and semantic regression tests are separate.

## Schema

Each file has `schema_version: 1` and an ordered `cards` array, plus an optional
`batch` label. Every definition requires a stable lower-case `id`, a unique
`name`, a `kind` and a fixed `mana` cost. The compiler derives the printed
color set from the cost; an optional `primary_color` selects which of those
colors is the native primary color.

| Field | Meaning |
|---|---|
| `description` | Optional authored descriptive text; not executable |
| `kind` | CREATURE, INSTANT or SORCERY |
| `mana` | Fixed generic and single-color brace tokens |
| `power`, `toughness` | Required for creatures |
| `subtypes`, `keywords` | Optional arrays of supported reference/native names |
| `artifact` | Optional boolean for creature definitions |
| `program` | Required for noncreature spells; optional target and ordered commands |
| `activations` | Up to one creature activation, with mana and program |
| `triggers` | Up to one creature trigger, with event and program |

Allowed operations and target combinations are checked in `catalog_input.py`
and then by the existing reference/native compilers. A stat modification
requires an explicit UNTIL_CLEANUP duration and both stat deltas. Unsupported
fields are errors, never silently dropped. This version excludes variable
costs, modal choices, other permanent types, target ranges, advanced layers,
and multi-activation or multi-trigger recipes. The actual native subtype and
keyword capabilities remain narrower than the complete reference enum.

IDs are appended only. To reproduce an installed catalog, pass **all** of
its authored JSON batches in their original order with `--check`. To append a
new batch, pass the old batches in the same order, then the new one. Do not
reorder existing records or reuse IDs. The hand-written base catalog and
reference RuleCards are reserved. Name validation is intentionally restricted
to printable unambiguous ASCII until the existing C++ text emitters have a
shared string-escaping implementation.

The generated action recipes are checked for presence for every authored spell
and supported activation. The schema does not parse rules text, fetch external
card definitions or automatically translate unsupported mechanics.

## Schema 2: variable damage and choose-one modes

Version 2 additionally accepts a spell with one X mana symbol and exactly
one DAMAGE command with `adds_x: true`, or a fixed-cost spell with 2–8
independently selectable `modes` (label and program). See
`choice_probe.json` for synthetic examples. These choices compile into
native rule programs, but the existing neural encoders reject parameterized
actions. They are **not ready for neural search**.

The compiler rejects this overlay by default. For diagnostic purposes only,
`--allow-rules-only` permits isolated staging, with
`overlay_neural_ready: false` and `rules_only_definitions` in the report.
Do not install these staged catalogs in production neural experiments.
Schema 1 remains accepted unchanged.

### Entity choice recipes (C07)

Use `run_catalog_choice_probe.py --entity-choices` to compile the authored
X/choose-one synthetic batch via the existing reference entity projector, then
test schema-5 full legal menus, numeric X arguments, chosen-mode semantic
bundles and stack features. The compiler deliberately requires
`--allow-entity-choices` to generate these recipes. Schema 1 pooled and
identity-only models are not supported for these actions; normal staging still
rejects them. The subset is a single variable damage command or fixed-cost
single-command draw, life gain or damage modes. Other modes, combinations,
payment forms and drafted targets are not enabled. Existing fixed recipes use
the original indexed path. Model widths are unchanged, but generated bundle
indices may change with catalog content; regenerate data and model embeddings
together. The fixture checks structural semantics, not learned policy strength.

### Wide native subtype storage (C08)

Native rule definitions reserve 512 bit positions (ID 0 is the none sentinel,
so up to 511 named subtypes). This does not expand the frozen 48-column neural
vocabulary or change the position image. Catalog staging rejects reordered or
expanded reference subtype enums by default.

Run `run_catalog_subtype_probe.py --wide` to check current catalog parity and
the existing subtype fixture, then build a separate high-ID fixture. The
validator appends synthetic subtype names only to the copied native header,
tests membership through ID 511 and checks all 512 indices at runtime. The
installed catalogs and reference worktree are not modified.


### Explicit legacy subtype projection (C09)

Extend both the Python `CardSubtype` enum and native `Subtype` enum by
appending matching names. Never reorder or remove existing IDs. The default
compiler still rejects any reference vocabulary extension. With
`--allow-subtype-projection`, the isolated worker freezes all three original
subtype-dependent feature vocabularies (membership, semantic categories and
schema-4 tactical requirement categories) and compiles
the full native subtype mask. New names have no dedicated model membership
column; semantic and tactical values outside the old category vocabularies use the
existing unknown-category markers. This is intentionally lossy, not a new model schema.

The report lists all added subtype names and each card with omitted membership
features, and does not mark projected cards as fully neural-ready. All three
entity schema width rows and the semantic width are checked. The adapter fails
closed on changes to the three reviewed reference modules, never
changes reference files, and does not affect the Python training runtime.
For training/inference with new subtype distinctions, migrate the neural
schema and regenerate data; do not mix the original Python feature encoder
with projected native training samples.

Run `run_catalog_projection_probe.py` to validate using isolated copies of the
reference and native sources, appended synthetic names and a synthetic card
with subtype ID 65. It checks strict rejection, byte-identical extended
baseline regeneration, explicit unknown-category encoding, per-card loss,
preserved known membership masks and native compile-time membership, then
runs native build and CTest. No live catalog is installed.

### Capability inventory and batch screening (C10)

`catalog_capabilities.py` inventories the authored input subset, the Python
rule IR, the native operation/target/event enums, keyword mappings and neural
subtype vocabulary separately. An enum name existing in the native engine
does not by itself mean it is authorable or neural-ready.

Pass one or more `--definitions` files in catalog order. Each card is screened
using the current authored decoder, native rule declaration compiler and Python
definition constructor. File-level errors and the first blocking failure per
card are collected without aborting the rest of the batch. Duplicate IDs/names
are checked across batches against the base and reference catalog. No card is
installed or run. Structured demand counts group mechanics on both blocked and
candidate cards; descriptions and free-form rules text are never interpreted.

A `rule_candidate` is **not** a tested playable card: full staging, action
recipe generation, native build and runtime semantics are still required.
Choice flags indicate the static subset, not a proof of legal menu witnesses.
The global projection flag is required when the reference enum is extended,
even when a specific card uses only known subtypes. Review the per-card
projection loss separately. Use `--fail-on-blocked` for CI exit status; without
it a completed screening report succeeds even when some requests are blocked.

For the synthetic smoke screen pass `probe.json`, `choice_probe.json`, and
`capability_probe.json` in that order. Expect nine cards: six rule candidates
(three fixed, two entity-choice, one rules-only) and three intentional
blockers (unsupported kind, operation and native keyword). The inventory
can also be generated without any definition inputs.

### Ordered authored manifests (C11)

Use a manifest to lock the identity order of an authored catalog. Create the
first manifest against the reference-only native baseline, then extend that
manifest when adding another batch. Paths are relative to the `Cards` root,
so the manifest can be committed and used from different machine locations.
The manifest stores the base identity digest, ordered batch paths, normalized
UTF-8 content hashes and each card's expected native ID. Normalization allows
Git/Windows newline and BOM differences but does not ignore real content edits.

`catalog_manifest.py --definitions <file> --output <new directory>` creates a
candidate `manifest.json`. To append a batch, also pass
`--previous <earlier manifest.json>`; supply only the new batch files.
Old paths, hashes and identities are retained. The live catalog must be the
original base or a complete-batch prefix of the manifest. No live files are
written. Copy the reviewed manifest to a tracked location under Cards and
commit the authored batches alongside it. Do not start a new manifest from
a live catalog that already contains authored overlays; use its previous
manifest instead.

Both `build_catalogs.py` and `catalog_capabilities.py` accept
`--manifest <manifest.json>` in place of all `--definitions` arguments.
Staging verifies the input hashes and resulting ID order; screening verifies
the same input lock. These checks do not install generated outputs, validate
runtime semantics, or guarantee every definition has a supported recipe.
Changing a previously locked file is deliberately rejected by this initial
append-only workflow; a future controlled revision workflow can allow edits
while preserving card IDs. Do not work around the lock by dropping batches.

Use `run_catalog_manifest_probe.py` to create two synthetic manifests, screen
the extended manifest, stage both versions, compare IDs and run a native
build/CTest on the combined stage. The synthetic choices still require the
entity-choice compilation option. All artifacts are isolated in the requested
output directory.

### Batch validation and authored runtime scenarios (C12)

`run_catalog_batch.py --manifest <manifest.json> --reference <reference Cards>
--output <fresh directory>` runs capability screening with blockers as errors,
manifest staging, native build and CTest. The default `--policy fixed` rejects
dynamic choices. Select `--policy entity` for the supported X/choose-one subset
or `--policy rules-only` for isolated rule tests. Lossy subtype extensions also
require explicit `--allow-subtype-projection`. Nothing is installed into the
live native directory.

Supply `--semantic-cases <file.json>` (repeatable) for authored scenarios.
Version 1 accepts initial hand/battlefield/library/graveyard/exile slots (library
order is ascending slot order per owner), player mana, and explicit cast,
default activation, and pass actions. Cast keys may specify payment form,
X, choose-one mode and one card or player target. Expected observations are
life totals, zones, battlefield power/toughness, mana and stack size. See
`batch_runtime_cases.json`. Scenario expectations are written by the author,
not derived from the compiled effect; each run checks action acceptance,
incremental hashes and undo to the starting position.

`--require-case-coverage` gates on every overlay ID appearing as a cast or
activation source in at least one scenario. This is **action-source coverage,
not branch coverage or formal proof of card semantics**. Other abilities,
multi-target declarations and more general state setups are not yet exposed
by this initial scenario format. Without scenarios the batch report leaves
runtime semantics unvalidated, even if the native regression suite passes.

Run `run_catalog_batch.py --probe` on the original baseline to generate the
combined synthetic manifest and validate its four definitions with five
authored scenarios plus the existing C02 fixed-program and C07 X/modal
neural-menu/stack-feature tests. The parent summary includes all steps,
generated identity count, readiness and scenario coverage. This is a
synthetic validation only; production batches still require authored tests.

### Core laboratory batch (C13)

`catalog_batches/core_lab_01.json` contains eight original research
definitions, independent of any published commercial set. It exercises
fixed-cost multi-color spells, artifact creatures, keywords, targeted
damage and destruction, ordered commands, self-enter and self-dies
triggers, and self-stat activations.

Schema 3 additionally accepts an untargeted SELF_DIES trigger command
`{"op": "GAIN_LIFE", "source_amount": "POWER"}` (or `"TOUGHNESS"`).
The amount is read from the source facts rather than a fixed operand;
`amount`, `adds_x`, non-death contexts and other operations are rejected.
Schemas 1 and 2 are unchanged. The existing neural effect vocabulary is
not extended; passing recipe checks does not prove that the model
distinguishes source-dependent life gain from other effects.

From the repository root, create a fresh manifest for this original batch
against the 113-card reference-only baseline, then run the general batch
validator with the accompanying `core_lab_01_cases.json`. The seven cases
cover every new ID as an action source, including a buffed creature whose
death trigger must use its last-known toughness. These cases are not a
complete keyword, timing or combat test suite. Keep the staged files
isolated until the runtime checks and review pass.

### Larger original research batch (C14)

`catalog_batches/core_lab_02.json` appends 36 fixed-policy definitions
(20 creatures, 16 spells) to the C13 manifest. It uses the existing schema
3 and exercises a wider range of colors, subtypes, artifact creatures,
keyword combinations, targeted and global effects, and ordered programs.
It is an original laboratory card pool, not a reconstruction of a commercial
set. The accompanying 36 authored runtime cases also interact with the
previous batch; validate both case files against the extended manifest.

Runtime scenario schema 1 now permits optional fields on an existing stats
assertion: `keywords` (exact native keyword set, snake_case names),
`artifact` (boolean: exact creature or artifact-creature type mask), and
`damage` (nonnegative marked damage). These assert live permanent facts,
not printed catalog rows. Older scenarios remain unchanged. Keyword
presence does not prove keyword combat behavior.

Starting from the reviewed C13 manifest, append C14 with
`catalog_manifest.py --previous <C13 manifest> --definitions
Cards/tools/catalog_batches/core_lab_02.json --output <fresh directory>`.
The expected count remains 157 when the reference baseline is 113.
Pass both runtime case files to `run_catalog_batch.py` with
`--require-case-coverage` for cumulative coverage of all 44 overlay IDs.

### Choices and additional target witnesses (C15)

The third original laboratory batch adds 80 fixed or supported entity-choice
definitions (40 creatures, 26 fixed spells, six X spells and eight modal
spells). It appends to the reviewed C14 manifest rather than replacing it.
The expected total is 237 (113 reference cards plus 124 authored definitions).

Run the batch with `--policy entity` and all three runtime case files.
The 14 dynamic definitions deliberately have no pooled legacy action
template; entity-choice tables must contain every mode and variable recipe.
The native model ABI is unchanged. Generated recipe checks are not a
guarantee that every selected effect has a distinctive semantic embedding.

Eight fixed spell definitions require new target witnesses. The isolated
worker routes only authored fixed programs with artifact, enchantment,
graveyard or stack targets to a dedicated probe. For ordinary actions the
unchanged reference probe is used. The stack witness uses the reference
differential counterspell position, adds the authored spell to the actual
priority holder's hand and enumerates freshly legal actions. No templates
are guessed from text. These witness paths require validation against the
full reference checkout; stand-in unit tests test routing, not that checkout.

The 101 new authored cases cover zero and positive X, every modal branch
(including both creature and player witnesses for damage modes), targeted
activations, death-source stats, artifact destruction, graveyard exile,
countering a live spell and interactions across the prior batches.
Cumulatively there are 144 cases with action-source coverage for 124 overlay
IDs. They check explicit state outcomes, incremental hashes and undo, but
do not exhaust the rules or measure network accuracy.

### Semantic identity boundary regression (C16)

The 336-column limit is for the explicit one-hot identity-only ablation,
not for the shared semantic encoder. Do not silently hash identities into
colliding columns, change the semantic vocabulary width, or train/load an
identity-only checkpoint on a catalog larger than its dedicated input width.

`run_catalog_capacity_probe.py --previous <reviewed manifest> --output
Cards/artifacts/catalog-16 --reference <reference Cards>` temporarily
extends the supplied manifest to the first over-capacity definition. On
the validated 237-card C15 catalog this adds 100 synthetic test records,
so the final two are IDs 336 and 337. These records and the temporary
manifest stay in artifacts: never use them as a production manifest or
commit them. The original source catalog and authored input files remain
unchanged. All earlier identities and all entity schema dimensions are
checked against the baseline. The original no-manifest C04 path remains
available.

Native CTest now loads a deterministic nonzero-weight schema-5 semantic
model, rejects the identity-only checkpoint, and exercises complete
legal menus and actual casting/undo for the final two boundary cards.
Dense entity/action bundle references are checked, and finite repeatable
inference is required with those definitions in hand, on the stack and
on the battlefield. This is a compatibility smoke test, not a trained
policy or model-quality comparison. Optional repeated `--semantic-cases`
rerun the previous authored scenarios; the capacity runner requires
action-source coverage of all previous overlay IDs when they are supplied.
The synthetic padding only receives the two explicit boundary tests.

### Native roster definition width (C16b)

The first C16 run exposed a separate native storage limit: the immutable
physical roster used an eight-bit definition ID even though the public
position image already uses a 32-bit definition ID. Importing any ID above
255 silently truncated it. This is unrelated to the 336-column one-hot
ablation. The internal roster now uses unsigned 16-bit definition IDs
with a compile-time guard against exceeding the representable range.
Physical card slots, public image layout, action packing and model widths
are unchanged. At a 256-slot roster the extra storage is 256 bytes.

The boundary test now casts each synthetic definition in its own root,
checks exact exported identities in hand, on the stack, on the battlefield
and after undo, and validates actual permanent facts. It also exercises
IDs 255 and 256 when they belong to the temporary padding. On the C15
manifest all four boundary IDs (255, 256, 336, 337) are covered.
Failure summaries retain the child report and log tail.

### Controller-scoped trigger and event lab (C18)

The authored input schema (not the neural schema) advances to version 4.
The coordinated reference patch appends seven event enum values and a
self-counter operation to the shared IR; the existing native event and
operation implementations are reused.

* `OTHER_CREATURE_ENTERS`: another creature enters under the source controller.
* `LIFE_GAINED`: positive life gain by the source controller.
* `ATTACKS`: the source is declared as an attacker.
* `OWN_CREATURE_ATTACKS`: one trigger per declared attacking creature the source controller controls.
* `OWN_ATTACK_GROUP`: one trigger for a nonempty declaration by the source controller.
* `UPKEEP` / `END_STEP`: the source controller's corresponding phase starts.
* `PLUS_COUNTER`: positive +1/+1 counters on the source (1–127; only creature
  activations or non-death triggers).
* Source-relative `ADJUST_STATS` with `UNTIL_CLEANUP` is supported in
  non-death triggers. Direct LIFE_GAINED-to-GAIN_LIFE trigger loops are
  rejected. The existing one-activation / one-trigger input limits remain.

`event_lab_01.json` contains 10 original test definitions, not published
set records. Its 21 runtime cases include negative controller and source
checks, zero life gain, per-attacker versus per-declaration behavior,
explicit trigger ordering and persistence versus cleanup. The runtime
case schema supports explicit initial priority/active player/phase, combat
declaration actions, trigger order indices, and exact counter, tapped,
phase and active-player expectations. Pure phase/combat scenarios must
specify both initial and expected phases; they do not count as cast or
activation coverage.

Run the reference adapter's tests first, then execute
`run_catalog_trigger_batch.py --reference <reference Cards> --output
Cards/artifacts/catalog-18 --jobs 6`. Use `--previous <C15 manifest>`
to verify a previously locked C15 manifest explicitly. If no manifest
is supplied, the runner uses the default C15 artifact if present;
otherwise it reconstructs the original three-batch order and reports
that decision. It refuses to use temporary capacity-padding manifests.
The expected dry-run catalog is 247 definitions (113 base + 134 authored),
with complete cumulative action-source coverage, preserved IDs and
unchanged entity model dimensions. All 165 cumulative scenarios are
rerun. The parent summary retains child logs and reports; no generated
tables are installed by this runner.

The tactical semantic vocabulary already represents these trigger
conditions; older feature schemas can represent some of them only as
unknowns. This does not add feature columns or guarantee that a trained
model distinguishes every mechanic. Noncreature-spell filtering,
additional trigger slots, and new effect families are intentionally not
included. Full reference generation and CTest are required before
accepting the batch.

### Fixed tokens, tap costs and mandatory target decisions (C19)

Authored input schema 5 (independent of neural schema numbering) adds:

* `CREATE_TOKENS` with `token` in `GOBLIN`, `SPIRIT`, `CAT` and an integer
  `amount` from 1 through 8. The adapter references the existing immutable
  token definitions; no new token identities, token-definition compiler,
  dynamic token counts, or attacking-token placement are introduced.
  Supported in spells, activations and untargeted triggers, except
  `OTHER_CREATURE_ENTERS` which would directly repeat its own event.
* `tap: true` on a creature activation, using the existing source tap
  payment and summoning-sickness policy, combined with the authored mana
  cost. No new mana-ability or sacrifice-cost recipe is introduced.
* One mandatory targeted `SELF_ENTERS` instruction: DAMAGE, ADJUST_STATS,
  DESTROY or EXILE, using the existing supported target kinds. The target
  is selected when the triggered ability is placed on the stack, then
  revalidated at resolution. Other targeted trigger events, multi-target
  or optional triggers are not included.
* `BECOMES_BLOCKED` and `ANY_CREATURE_ATTACKS` with their existing native
  event scopes. The latter is not controller-restricted.

The runtime case generator accepts explicit `target_trigger` and `block`
decisions (neither counts as cast/activation coverage), exact counts of
the three existing token definitions on the battlefield by owner, and
whether a particular slot currently has a legal activation in the menu.
The 23 new authored cases cover spells, entry/death effects, both
players' token ownership, a draw continuation, token-entry interaction
with C18, target selection and removal, missing artifact targets,
temporary buffs, tap costs, summoning sickness, and attack/block
events. The 14 new definitions are original test witnesses only.

Run `run_catalog_token_batch.py --reference <reference Cards> --output
Cards/artifacts/catalog-19 --jobs 6`. The common fixed-batch runner now
uses a plan specifying locked prior batches, count, case count and
previous manifest location. C18 remains runnable with its original
CLI. C19 defaults to the C18 manifest at
`Cards/artifacts/catalog-18/manifest.json`; alternatively provide
`--previous` explicitly. The expected staged count is 261 (113 base
plus 148 authored); 188 runtime cases must pass with unchanged entity
dimensions and stable prior IDs. No staged outputs are installed.

The existing token identities and tactical trigger/effect vocabulary are
reused. Full five-table generation, entity/action recipe checks and
Windows CTest remain required on the real reference checkout. The
mechanism tests are not exhaustive rules or trained model quality
tests. Sacrifice costs, arbitrary custom token definitions and other
death-event scopes are separate future work.

### C20: death events, ordered triggers, explicit sacrifice costs (schema 6)

Schema 6 keeps the earlier versions valid and adds the following bounded
authoring primitives:

* `OTHER_OWN_CREATURE_DIES`, `OTHER_CREATURE_DIES` and
  `OPPOSING_CREATURE_DIES`: use the controller immediately before a
  creature leaves the battlefield and exclude the observing source.
  Simultaneous deaths are captured before removal.
* Up to four triggers in declaration order. A single trigger retains
  its original key; multiple triggers receive stable zero-based suffixes.
  One activation per creature remains the authoring limit.
* An activation may have a `sacrifice_subtype` (e.g. `"ELF"`) in addition
  to its fixed mana cost. The payment is one explicitly selected controlled
  creature with that subtype. It can be the source if eligible. Its native
  `cost_card` is separate from the effect target. Tap plus sacrifice,
  other sacrifice predicates, and multiple cost selections are not supported.

The 16 new original lab definitions have 28 authored scenarios, including
simultaneous deaths, ordering and target decisions, exact sacrifice menus,
self sacrifice, distinct target/payment, and legacy subtype payments.
The existing 113 native definitions had 84 missing subtype memberships
relative to the existing reference schema-4 masks, on 66 definitions.
The static catalog now completes those memberships without modifying the
generated baseline files or the neural feature widths. With
`--require-subtype-parity`, the staged runtime fixture emits static
assertions for every staged definition and every one of the 48 existing
neural subtype columns. This gate does not assert projected extension
subtypes that are not represented in those columns.

Run `run_catalog_death_batch.py --reference <reference Cards> --output
Cards/artifacts/catalog-20 --jobs 6`. The previous C19 manifest is
required if provided explicitly (otherwise the runner finds it or
reconstructs the fixed ordered inputs). The staged target is 277
definitions (113 base + 164 authored) and 216 cumulative cases.
The staged catalogs are not installed. No trained-model quality or
reference-vs-native differential execution result is implied by these
checks. The fixed tactical vocabulary does not gain a separate feature
column for the opposing-only controller qualifier.

### C21: standalone permanents and restricted choices (schema 7)

Schema 7 adds two permanent card kinds, `ARTIFACT` and `ENCHANTMENT`.
These are standalone (not Equipment or Auras), have fixed mana costs,
and may use the already supported noncreature-compatible triggered
programs and one activated ability. Creature-only self events and
source stat/counter effects are rejected on these kinds. No new
continuous effect, attachment, or mana-production instruction is implied.

An activation can use `"sacrifice": "SELF"`, `"CREATURE"`, or
`"OTHER_CREATURE"`. These choices use the existing explicit
`cost_card` binding. The last two select a controlled creature; the
second permits the source if eligible, while the third excludes it.
Self sacrifice accepts a controlled standalone artifact/enchantment or
creature as appropriate. Noncreature sacrifice uses a battlefield-to-
graveyard move rather than the creature-death path, so it does not
raise creature-death subscriptions. The legacy `sacrifice_subtype`
field is unchanged; mixing sacrifice predicates or tap and sacrifice
is rejected.

A fixed program may use `"target_relation": "OWN"` or `"OPPOSING"`
on creature, artifact, enchantment or player targets. `ANY` (the
default) has no controller restriction. The `PLAYER` target kind
accepts DAMAGE and never includes creatures. These restrictions use the
same native legal-menu enumeration and resolution revalidation as
existing TargetSpec records. Variable-X and modal programs do not
accept new restricted/player-only target forms yet. New reference
semantic predicates describe their printed query and qualifiers in the
existing semantic vocabulary; no model feature columns are added.

The runtime fixture now accepts exact `target_choices` sets for casts,
activations and triggered target decisions, and `permanents` assertions
for exact type masks and optional tapped state. Tests include ownership,
hexproof, selecting only the intended creature payment, noncreature
self-sacrifice, triggering on creature but not artifact deaths, and
immediate artifact tap activation after casting.

Run `run_catalog_permanent_batch.py --reference <reference Cards>
--output Cards/artifacts/catalog-21 --jobs 6`. The 26 original C21
witnesses and 37 new cases bring the cumulative stage to 303 definitions
(113 legacy + 190 authored) and 253 cases. The C20 manifest and all earlier
runtime-case inputs are preserved; the previous manifest is validated
before appending, and subtype parity is required for every staged
definition. No staged outputs are installed. These are mechanic
validation witnesses, not a published expansion set import. The staged
five-table generation and model-dimension checks, reference tests and
Windows CTest still need to run against the real checkouts.

### C22: continuous stat modifiers and creature groups (schema 8)

A permanent can declare one to four live static stat modifiers. A
`SELF` modifier requires a creature source and may have a
`minimum_life` threshold; an `OTHER_OWN_CREATURES` modifier excludes
its source and can filter the affected creatures by one `subtype`
and/or all `required_keywords`. The two stat deltas are signed bytes
and at least one must be nonzero. These modifiers use the existing
battlefield-anchored native static rules, not resolved temporary effects.

For example, the following fields describe a static recipient filter:

```json
"continuous": [
  {"recipient": "OTHER_OWN_CREATURES", "subtype": "ELF", "power": 1, "toughness": 2}
]
```

Untargeted fixed commands can declare a creature `group` with
`controller` (`OWN`, `OPPOSING` or `ANY`), optional `subtype`,
optional `excluded_keywords` (exclude creatures with any listed
keyword), and optional boolean `exclude_source`. The supported
commands are `MODIFY_GROUP` (signed power and toughness deltas,
`UNTIL_CLEANUP`) and `DESTROY_GROUP` (no amount or duration).
Groups are not targets, so hexproof does not itself protect a creature;
destruction still respects indestructible. An explicit keyword filter
can exclude a creature that has hexproof. Group stat adjustments select
current battlefield incarnations at resolution and do not affect later
entrants. Static filters are live and do affect later eligible entrants.

```json
{"op": "MODIFY_GROUP", "group": {"controller": "OPPOSING", "excluded_keywords": ["flying"]},
 "amount": -1, "toughness": -2, "duration": "UNTIL_CLEANUP"}
```

Group stat commands can be used in fixed spells, one-step activations,
and the existing supported non-death, untargeted trigger programs.
Group destruction is supported in fixed spells and activations.
Group commands are not supported in modal or variable-X programs.
The native group modifier applies every stat change before checking
lethal creatures, so death triggers see the same simultaneous group.
No new attachment, mana cost modifier, group damage, subtype-changing
effect, or replacement authoring is included in this schema.

Run `run_catalog_continuous_batch.py --reference <reference Cards>
--output Cards/artifacts/catalog-22 --jobs 6`. The 31 new original
lab definitions and 38 scenarios produce 334 staged definitions
(113 legacy + 221 authored) and 291 cumulative runtime cases. Cases
include overlapping static rules, live threshold transitions, source
exclusion, later entrants, cleanup, scoped destruction, and simultaneous
deaths from toughness reductions. Existing manifest order and subtype
parity gates remain required; no generated outputs are installed.

The reference semantic AST retains the typed static/creature-group facts.
The existing fixed neural vocabulary is not expanded: static duration,
life thresholds and group filters are only partly expressible in those
model features. The stage gate checks generation, widths and recipes,
not model quality, perfect neural representation or complete
reference/native differential execution. The C22 records are original
mechanic witnesses, not commercial set records.

### C23: colored mana production and generic spell reductions (schema 9)

A creature, artifact or enchantment can define one to five pure tap-for-mana
abilities. Each ability produces one color in a bounded integer amount (1–8).
Optional `power_threshold` and `enhanced_amount` must occur together: if
the controller has a creature with at least the threshold's current power
(including the source), production increases to the enhanced amount.
Distinct colors appear in authored activation-index order, not enum order.

```json
"mana_abilities": [
  {"color": "GREEN", "amount": 2},
  {"color": "BLUE", "amount": 1, "power_threshold": 4, "enhanced_amount": 3}
]
```

Pure mana abilities do not use the stack. The existing native mana planner
uses the same amount calculation as explicit activation. Creature tap
abilities respect summoning sickness and haste; noncreature permanents can
tap immediately. A source may not mix these abilities with ordinary
activations yet. Colorless production and additional mana-ability costs
are outside this bounded authoring schema.

Static modifiers may reduce the generic portion of spell costs for
`OWN_CREATURE_SPELLS`, `OWN_ARTIFACT_SPELLS`,
`OWN_INSTANT_SORCERY_SPELLS`, or `OWN_SPELLS`. Only the creature
scope accepts optional subtype/keyword filters. Reductions are additive,
floor at zero generic mana, and never reduce colored requirements.
The authored reference restriction is spells cast from the hand.

```json
"continuous": [
  {"recipient": "OWN_CREATURE_SPELLS", "subtype": "ELF", "generic_discount": 2}
]
```

Run `run_catalog_mana_batch.py --reference <reference Cards>
--output Cards/artifacts/catalog-23 --jobs 6`. The stage extends C22
with 31 original lab definitions and 77 runtime cases for a total of 365
definitions (113 legacy + 252 authored) and 368 cases. The native runtime
asserts manual activation, automatic payment, conditional amounts, source
readiness, legal mana activation ordinals, filtered/stacking discounts,
colored-cost floors, incremental hashes and undo. Menu-only cases need no
actions; they must explicitly identify the initial and expected phase
and do not count towards action-source coverage. Generated mana recipes
must be complete in all three entity tables. The combined report also
requires the semantic-only model to load at 365 IDs and the identity
model to fail closed, without changing feature dimensions.

The AST describes the new conditions and reduction scope, but the
existing fixed neural vocabulary remains unchanged and is not guaranteed
to distinguish every qualifier. This is a staged mechanism laboratory,
not installed commercial-set coverage or a full reference/native
differential test.
