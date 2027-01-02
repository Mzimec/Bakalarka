# R1-A–C: generalized rules architecture — first development checkpoint

Base: the validated native C65 tree. This is a separate development branch, not an
installation of new official set cards. The schema-9 catalog compiler and tables
remain the active catalog path until integration. Schema 10 initially describes
**ability modules**, not complete card definitions.

## A. Architectural audit

The original engine already has valuable reusable systems: reversible flat state
and incremental hash, priority and stack resolution, mana solving, combat,
replacement replay, event capture, layered characteristics, information-set
search and inference. Preserve those mechanisms; do not rewrite them merely to
create a new DSL.

Observed coupling in the C65 source:

| Boundary | Evidence | R1 direction |
| --- | --- | --- |
| Authored syntax | `catalog_input.py` is ~2,415 lines including normalization, semantic validation and restrictions inherited from the native compiler. | A strict front end resolves names/types and emits a single typed tree. Keyword sugar expands before type checking. |
| Rule IR | `catalog_compiler/ir.py` is ~653 lines. `CountSelector`, `CreatureGroup`, `CreatureTargetFilter`, `Program` and native `TargetSpec` encode overlapping concepts with different options. | A common compositional selector expression and separate targeting/selection policy. |
| Dynamic values | Legacy `ScalarExpr` stores a kind plus operation-specific slots; `Command` has independent amount/source/condition/search/group operands. Named scalars have eight fixed slots and synchronous restrictions. | Typed recursive expressions and lexical bindings, compiled to fixed slots. Choice/suspension lifetime is a separate concern. |
| Runtime | `rules/effects.cpp` is ~2,946 lines. Operations such as damage-by-count and modify-by-count mix calculation with action. Several distinct resolution dispatch paths exist. | Uniform semantic program dispatch, with effect adapters calling the existing runtime primitives. Specialize at lowering rather than at authoring. |
| Turn history | A single `life_lost_this_turn` word previously packed life changes, attacks, deaths, first/second casts and draw counts. | Explicit journaled counters; structured events and event-local captures in the next stage. |
| Neural lowering | `program_projection.py` (~933 lines) and `neural_tables.py` (~502 lines) independently restrict admitted mechanics to fit fixed features. Many queries and conditions become explicit unknown nodes. | Semantic graph generated directly from the typed IR; runtime lowering no longer dictates the graph. Dynamic-state and action features designed separately. |
| Installation | `stage_native_catalog.py` requires all five native tables with frozen dimensions and exact prefix checks. | Keep old tables as the regression oracle; eventually install a versioned semantic catalog and new model family together. |

C65 corpus audit: 1,119 source records, 417 strict passes, 680 decode blocks,
15 runtime classification blocks, 7 neural classification blocks. These are
exclusive **primary** reasons, not independent operations. Common blockers:
named result producer (43), trigger event (24), gift (18), offspring (17),
targets (14), enchant/equip (12 each). A more expressive selection/binding/
continuation representation is likely more useful than one opcode per keyword,
but these figures do not prove that the new IR alone implements those cards.

## B. Implemented semantic core

`semantic.py` creates immutable typed nodes. The front end validates unknown keys,
operand types, duplicate names, lexical dominance, bounded query nesting,
scope boundaries, explicit public zones and installed subtype names. There is
no implicit target or conversion of an integer into a player.

* Types: int, bool, player, live public object/permanent, nullable object identity,
  query, unit. A nullable source may be tested for existence or compared by
  identity; reading its characteristics is intentionally excluded until
  last-known-information semantics are designed.
* Expressions: signed integer arithmetic, min/max, comparisons, short-circuit
  AND/OR, conditional expressions, player life, opponent, object properties,
  type/subtype tests, count/sum folds, turn-history queries.
* Bindings: `let` captures the current value once; the program can later read a
  mutated game state independently. Query-local variables and branch-local
  variables cannot escape. A reference is represented by a stable slot only
  after validation.
* Statements: ordered sequences, local definitions, conditional branches,
  explicit recipient and amount for gain life, lose life, draw and mill.
* Queries: battlefield/graveyard/exile, composable boolean filters, bounded
  nested aggregates. Control, power, toughness and tapped reads require a
  battlefield binding; owner and printed characteristics work on public
  objects. Noncreatures contribute zero to power/toughness arithmetic.
* Arithmetic is explicitly saturating in [-1,000,000, 1,000,000]; nonpositive
  effect amounts are no-ops. This is a defined prototype range, not a promise
  that extreme legacy states are semantically identical.

Example ability module:

```json
{
  "schema_version": 10,
  "abilities": [{
    "id": "count_and_gain",
    "program": [
      {"let": "n", "value": {"op": "count", "select": {
        "zone": "BATTLEFIELD", "bind": "c", "where": {"op": "and", "args": [
          {"op": "has_type", "object": {"ref": "c"}, "type": "CREATURE"},
          {"op": "eq", "args": [
            {"op": "controller_of", "args": [{"ref": "c"}]}, {"ref": "controller"}
          ]}
        ]}
      }}},
      {"do": "gain_life", "player": {"ref": "controller"},
       "amount": {"op": "add", "args": [{"ref": "n"}, 1]}}
    ]
  }]
}
```

`bytecode.py` folds constants, emits forward branches, lowers local identifiers
into frame indices and emits pure predicate/value fragments for queries. The
native `semantic_vm.hpp` interpreter has bounded 32 local slots, 64 operand
slots, query depth 2, no interpreter heap allocation, and traverses the host's
existing zone bitsets. These are implementation bounds, not retained neural ABI
limits. General programs that can suspend were not admitted at R1-A–C; see the R1-E checkpoint below.

`graph.py` emits the same unoptimized typed semantics as a versioned graph
with ordered operand edges and explicit use-to-declaration edges. The graph
does not depend on card IDs, text, bytecode, fixed feature widths or a manually
assigned card recipe. Alpha-renaming a local binding leaves the output unchanged.
It is lossless with respect to the admitted semantic tree, **not** a trained
neural architecture or a complete game-state encoding.

## C. Native vertical integration

A new immutable program operand on the existing `Command` dispatches R1
bytecode from normal spell or trigger resolution. The host delegates all
mutations to the original player effects, replacements, event capture, undo
journal and trigger/stack settlement. The native tests use synthetic fixture
definitions staged into a disposable catalog; they do not alter installed
identities or card definitions. The old neural rows in that fixture are
deliberate metadata placeholders. It is not installable or suitable for
training or policy evaluation.

The packed turn-history word is replaced by `TurnHistory`: life lost/gained
amounts, nonempty declared attack groups, spells cast, cards actually drawn
per player and aggregate creature deaths. Counts saturate at signed 32-bit max
and reset on the next turn. Tracking remains feature-gated for the existing
fast path. Cast/draw occurrences use the exact counter, not a saturated
first/second bit. Snapshots reject negative/pre-game history. All eleven words
are included in journal/hash and public information-set digest.
`PositionImage` grows 40 bytes compared with C65 (85,340 → 85,380 bytes in the
tested layout). The packed-state ABI is intentionally broken; recompile all
native consumers, update foreign-function structs, and invalidate old binary
snapshots, search caches and benchmark corpora that store the old layout.

Replacement replay from the existing runtime restarts the bounded synchronous
program with a fresh frame; the original reversible boundary determines the
restart. The fixture verifies both acceptance and rejection of an optional
draw replacement, and an entry trigger whose original source has left play.

## Migration experiment

`legacy_adapter.py` conservatively translates already-decoded, compatible
schema-9 program bodies. It rejects targets, event bindings, payment-dependent
amounts, unsupported operations and unsupported operands rather than inventing
rules. It preserves one evaluation of a captured amount when both players
are affected and preserves conditional evaluation timing. Costs, trigger
events, legality, continuous effects and complete card behavior are **not**
migrated by this tool.

On the C65 staged catalog (113 legacy + 365 appended definitions):
478 definitions examined, 406 executable program bodies, **75 translated
candidate bodies, 331 blocked**. All 75 generate bytecode and semantic graphs;
individual native parity was not established. The primary migration blockers
start with targets (123), token operands (50), duration (28), counters (18),
search (16), scry (14); not a card-playability count. Current production
coverage is unchanged. The audit makes the next required runtime abstractions
visible instead of treating each card as a separate task.

## Commands

From the repository root:

```powershell
python -B -m unittest discover -s Cards/tools -p test_rules_ir.py -v

python -B Cards/tools/compile_rules_ir.py `
  --definitions Cards/tools/rules_ir/fixtures/abilities.json `
  --output Cards/artifacts/r1-module

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File Cards/tools/rules_ir/validate_r1.ps1
```

The last command stages a disposable native fixture, builds its probe, and
runs normal stack actions. Add `-FullRegression` to run existing C65 catalog
validation as well. If a folder exists, choose a fresh run name. To regenerate
migration statistics, supply the existing legacy batch and the reviewed C65
merged selected batch as repeated `--definitions` arguments:

```powershell
python -B Cards/tools/audit_r1_migration.py `
  --definitions Cards/tools/catalog_batches/set_catalogs/legacy.json `
  --definitions <path-to-C65-selected_definitions.json> `
  --output Cards/artifacts/r1-migration
```

No live generated catalog files are modified by these tools.

## Next integration work (R1-D/E)

1. **Selections and results**: typed object collections/ordered views,
   count/sum/distinct, bounded target/choice cardinality, named object results,
   scope and zone-incarnation validity. A selector describes the set; a
   selection policy describes choosing, targeting, ordering, or iterating it.
   Use native bitsets for hot fixed filters, compact handle lists only when
   identity/ordering must be retained. Add target legality/revalidation rather
   than letting programs bypass legal-action enumeration.
2. **General effects and suspension**: native operations for moves, counters,
   tokens, attachment and layer programs. Compose branches/loops from those
   primitives. Explicit state for pending choice and captured bindings;
   distinguish simultaneous object mutations from sequential iteration.
   Reuse existing replay/undo where practical and benchmark compact frames
   versus replay for longer programs.
3. **Events and replacement effects**: common event type/actor/subject/
   before/after fields; filter expressions plus snapshots for old object
   characteristics. Replacement operates on a proposed event, triggers see
   actual committed events, APNAP and stack settlement remain native.
   General occurrence counts per event/filter scope, delayed ability programs
   independent of source lifetime, and per-ability frequency gates.
4. **Ability wrappers and keyword macros**: typed cost/program/trigger/
   replacement/continuous declarations in a full schema-10 card format.
   Mechanic aliases expand to a composition, not a separate C++ case.
5. **Migration and neural representation**: move existing definitions only
   after equivalence tests; preserve identity where convenient, not at the
   cost of IR correctness. Separate dynamic state, action and static graph
   features, including variable binding/choice and event context. Version
   artifacts and retrain models; do not preserve legacy tensor widths.
6. **Performance gate**: compare the same frozen positions and deterministic
   matches before/after; measure action generation, rule application/undo,
   memory, and MCTS expansions per CPU-second. Keep constant simple effects
   on specialized paths until a measured replacement is competitive.

The objective is smaller cost per future card, not maximum apparent coverage
at the cost of silently incorrect semantics.

## R1-D checkpoint: live object bindings and compositional mutation

Schema 10 remains an **ability-module** format. A module may now declare
`"target":"object"` or `"target":"player"` for exactly one required binding
provided by its owning schema-9 spell/trigger/activation. The existing target
specification continues to determine its legal candidates, capture revision,
and revalidate at resolution. The semantic program is the complete resolving
body (one command); do not attach it after other legacy targeted instructions,
or use it as an optional/multi-target continuation. It does not own costs,
filters, targeting restrictions or the ability wrapper yet.

The `target` value is immutable within the program, including the original
revision. An old reference can be tested using `exists` and narrowed using the
pure expression `if_live`: specify a public `zone`, local `bind`, `then` and
`else` expressions of the same scalar type. Characteristic reads are only
legal through a live object or an active query binding, not a bare `source`
or `target`. The local cannot escape to a later mutation. For example:

```json
{"id":"reusable_tap_and_read","target":"object","program":[
  {"let":"before","value":{"op":"if_live","object":{"ref":"target"},"zone":"BATTLEFIELD","bind":"c","then":{"op":"power","args":[{"ref":"c"}]},"else":0}},
  {"do":"tap","zone":"BATTLEFIELD","object":{"ref":"target"}},
  {"do":"gain_life","player":{"ref":"controller"},"amount":{"ref":"before"}}
]}
```

A single effect may accept an incarnation-qualified `object` and `zone`, or a
`select` using the same public-zone selector grammar as `count` and `sum`.
The following primitives are available:

| Effect | Semantics |
| --- | --- |
| `tap`, `untap` | On a live battlefield permanent. |
| `add_counters` | Positive amount of +1/+1 counters on a live creature; other counter types remain unsupported. |
| `modify_until_cleanup` | Uniform power/toughness deltas and optional `grant_keywords` list on live creatures; uses existing native cleanup and group lethal settlement. |
| `destroy` | Battlefield permanents, respecting indestructible. |
| `exile`, `return_hand` | Move from the declared public zone; returning goes to owner's hand. |
| `sacrifice` | Single live permanent controlled by the resolving player. |
| `create_tokens` | Explicit player, amount and linked symbolic token definition; uses entry replacement and existing token allocator. |

For example, the following selects the complete matching set before modifying
it. It does not need a distinct native opcode for an army-wide buff:

```json
{"do":"modify_until_cleanup","select":{"zone":"BATTLEFIELD","bind":"c","where":{"op":"and","args":[{"op":"has_type","object":{"ref":"c"},"type":"CREATURE"},{"op":"eq","args":[{"op":"controller_of","args":[{"ref":"c"}]},{"ref":"controller"}]}]}},"power":1,"toughness":1,"grant_keywords":["vigilance"]}
```

Every batch evaluates its uniform operands and its full membership before
mutation. The VM uses a bounded incarnation list; host code uses the existing
native zone batch, tap, counter, modifier, token and replacement machinery.
No separate persistent collection or hidden-zone query is introduced. Native
feature discovery includes token creation, keyword grants and toughness
modification before allocating the position. Token definitions are linked
against the exact native catalog source, and native execution validates the
linked definition kind. This version permits only the explicitly enumerated
non-triggered keywords; prowess or other triggered-grant scheduling is outside
this milestone. `has_keyword` is a live battlefield expression.

Graph version 2 describes the new typed operand and binding edges, including
`if_live` declarations and keyword nodes. Token references are symbolic links
to the token definition (the graph does not yet embed that definition's
semantic graph). Neither the target legality wrapper nor a model architecture
is generated here. Do not feed the staged old neural rows to training.

### Updated migration and validation scope

The adapter now translates compatible one-required-target bodies, direct
object operations, group operations with supported selectors, fixed token
creation, temporary stat/keyword modifications, and player drains. Exact
existing target filters, costs, trigger definitions and event metadata still
belong to the owning schema-9 wrapper. Missing event/LKI bindings, choice
continuations, raw draft decoding and unsupported conditions fail closed.
On the same 478-definition, 406-body C65 input, 269 bodies translate (R1-A–C:
75); 137 remain blocked (previously 331). These are **not playable card
counts**. Individual old/new parity is not established by compiling the
semantic body. The separate production corpus audit still has 417 strict
passes and 702 blocked records (680 decoder, 15 runtime classification, 7
legacy neural classification).

Use the existing `validate_r1.ps1` to exercise the enlarged synthetic fixtures.
The compiler links token references against the supplied native catalog, so
compiling a migrated module that includes uninstalled token IDs requires a
**disposable staged native tree** containing the matching C65 rule/catalog
tables. Never replace the live generated catalog with this fixture. The
separate JSON migration output reports the target binding type per body.

### Remaining architecture work

Next: resumable choices/ordered object collections, mandatory/optional and
variable target cardinality, per-object named results, structured events and
last-known-information, damage-source context, generalized replacement and
continuous/layer programs. Then migrate full wrappers/cards and build the
runtime and neural projections from a shared semantic catalog. At R1-D the runtime remained deliberately synchronous except for replay of native
replacement decisions. Full MTG-equivalence, model integration and simulation
throughput measurement remain integration milestones.

## R1-E checkpoint: persistent player decisions

The same typed ability tree now lowers to four resumable choice primitives.
The VM yields only at a statement boundary with an empty operand stack; the
native decision menu, legal-action generation, zone movement, replacements,
priority system, and information-set search remain authoritative.

| Statement | Meaning |
| --- | --- |
| `scry` | Select and order the viewed library prefix, with rejected cards placed at the bottom. |
| `surveil` | Select and order the viewed prefix, moving rejected cards using normal zone batches and replacements. |
| `discard` | Explicit player and dynamic amount; native draft selects up to available hand size, moves the chosen cards together. |
| `search_library` | Full library search with shuffle, or private prefix selection with explicit destination and remainder disposition. |

For example, the following is a synthetic reusable program rather than a
particular printed card:

```json
{"id":"inspect_and_continue","program":[
  {"let":"before","value":{"op":"life","args":[{"ref":"controller"}]}},
  {"do":"scry","player":{"ref":"controller"},"amount":2},
  {"do":"draw","player":{"ref":"controller"},"amount":1},
  {"do":"discard","player":{"ref":"controller"},"amount":1},
  {"do":"search_library","player":{"ref":"controller"},"selection":{
    "kinds":["LAND"],"maximum":1,"destination":"HAND","reveal":true}},
  {"do":"gain_life","player":{"ref":"controller"},"amount":{"op":"sub","args":[{"ref":"before"},19]}}
]}
```

Search selections support the existing native descriptor's type and subtype
filters, basic/basic-or-subtype, type-or-subtype, mana-value bounds, cardinality,
destination, reveal, tapped entry, optional full search, prefix length and
remainder to graveyard, exile or random-order bottom. The semantic graph
contains these named fields; only the runtime compiler emits native masks
and immutable descriptor addresses. Full selection always shuffles;
prefix selection never shuffles the untouched tail.

A pointer-free `SemanticContinuation` records the immutable definition and
owning ability index, next bytecode offset, original controller, source
revision, original target and revision, current chooser, requested amount,
and 32 scalar slots. This grows the snapshot by 168 bytes; the native ABI moves
from 36 to 37. The state is journaled and hashed just like the other rules
state. Snapshots check the definition and choice opcode, bounds, remaining
draft cardinality, and scalar slots. Old binary snapshots are not compatible.
No legacy Python gameplay edits are required for these native fixtures, but
all FFI/native clients that exchange the old snapshot must be rebuilt or
updated before use.

A normal choice commits the prefix. Resuming executes the suffix with the
captured scalar frame, not a replay of earlier private information. A
replacement encountered during the next action can still rewind that action
to its own existing native replacement boundary; it cannot replay the
committed prefix. Pending triggers remain deferred until the complete body
has resolved. Search information keys include public frame state, canonical
source/target references, and separate private library/hand knowledge.
Surveil order is treated as a scalar action parameter, not an object ID.

Current bounds: scry/surveil have literal counts 1–4, library selection and
prefix capacities are 8, and a suspending program may persist scalar integer,
boolean and player bindings but not object-local bindings. Source and required
target identities are captured separately. Suspensions must occupy the
complete immediate spell, nonoptional triggered body or activated body, not
a nested legacy continuation or modal/optional wrapper. The legacy body
translator rejects these unsupported combinations. General selected-object
result collections, dynamic target cardinality, event subject/LKI bindings,
and generalized damage context remain future work.

On the same 478-definition, 406-body C65 input, R1-E translates **326** bodies
(R1-D: 269), with **80** blocked (R1-D: 137). All 57 newly translated bodies
use the shared choice/libraries infrastructure. These are translation
candidates, not newly installed playable cards. The production corpus
screen remains unchanged at 417 classification passes and 702 blocked
records; the schema-10 full-card front end and runtime/neural catalog
integration are still outstanding. Fixture legacy neural rows remain
placeholders and must not be used to train a model.

The R1 fixture covers sequential choices, scalar capture, mid-choice snapshot
reload and execution, malformed continuation rejection, deferred triggers,
empty choice menus and failed draw, source removal before ability resolution,
replacement replay, cross-player selection, partial search drafts, full and
prefix library selections, information-set search and undo. Use
`validate_r1.ps1 -FullRegression` against a disposable scratch catalog.

## R1-F checkpoint: typed damage, events and last-known source state

Damage is an effect rather than a life-loss alias. Its recipient is a typed
player, object reference, or discriminated player-or-creature target. The
same operation also accepts a public battlefield selector. All selected
incarnations are snapshotted before applying damage; existing shared-budget
replacement ordering, damage marking, lifelink, deathtouch and lethal zone
batches remain authoritative. 'counter_spell' accepts only a stack-spell
binding and shares the existing uncounterable check and stack removal.
'fight' accepts two object references, checks live creature incarnations,
and delegates to the existing simultaneous fight implementation.

Example of a reusable ability fragment:

```json
{"id":"damage_probe","target":"damageable","program":[
  {"do":"damage","recipient":{"ref":"target"},"amount":3}
]}
```

A trigger can declare `"event":"player"` or `"event":"object"` independently
of its chosen target. `{"ref":"event_subject"}` uses that captured binding;
object effects never follow a stale incarnation. Queries additionally admit
color, plus-counter count, attacking and declared-attacker predicates.
The source LKI expressions `source_power_lki`, `source_toughness_lki`,
`source_counters_lki` share the snapshot used by damage. Ordinary live
characteristic reads remain available using `if_live`.

For semantic triggers and activations reading source facts, capture the
source on the stack, then refresh it at its actual zone departure before any
member of a simultaneous move is committed. Record controller plus one
alongside its evaluated characteristics. A synchronous executing program
has a stack-local observer for a source moved by its own effects. All durable
captures use the existing journaled stack and pending-trigger rows. Native
damage replacements also receive the captured definition rather than
re-reading a recycled slot. Native ABI moves from 37 to 38 because
`TriggerFacts` grows by one word; rebuild FFI consumers and discard old
binary position snapshots. The legacy schema-9 production catalogs are not
regenerated by this stage.

This remains a body migration checkpoint, not a full card installer.
Programs needing semantic event bindings or source LKI across a resumable
choice are deliberately rejected until those fields are persisted in the
continuation. Optional/multiple target wrappers, X/payment amounts,
attached-object bindings, delayed/token choices, and generalized layers
remain separate migration problems. Existing native limitations also apply
to the new primitives. Graph output is not yet a trained neural encoder.

Run `validate_r1.ps1 -FullRegression` for the integrated native probes.
On the unchanged C65 decoded corpus the adapter now translates 364 of 406
bodies (R1-E: 326), leaving 42 blocked in 15 primary categories. The
`audit_r1_migration.py` output includes a machine-readable CSV of every
blocked body; the full generated module can be compiled against a
disposable staged C65 native catalog. The production corpus classification
audit is separate (417 classified, 702 blocked out of 1119 draft records).
Neither metric is a count of playable installed cards.

## R1-G checkpoint: composable choices, successors and scheduled token batches

The semantic program is still the single source for the runtime bytecode
and semantic graph. R1-G adds generic operations rather than new card
implementations:

* `{"choose":"branch","player":{"ref":"controller"}}` binds a Boolean
  decision to a lexical local. Its subsequent `if` may execute either
  arbitrary program, not just counters or tokens. Both branches share
  the normal native decision menu, hash and undo journal. Prefix effects
  are committed once; no priority window is opened.
* `force_sacrifice` selects the player and count and uses the existing
  native creature-sacrifice menu, committing its selected objects together.
  A choice with no candidates is skipped.
* `create_tokens` accepts an optional typed `attacking` defending-player
  expression and `delay` ("SACRIFICE" or "EXILE"). It uses native
  token entry and delayed batches, including replacement replay. The
  existing delayed-member bound still applies.
* `same_as_source` compares canonical definition identity (not a card
  name string), `attached_to` returns the current attached object's
  incarnation or a missing reference, and `in_zone` tests an exact
  incarnation. `moved_to` explicitly admits a one-revision successor
  in graveyard or exile; an ordinary reference never follows a move.
* `return_battlefield` / `return_battlefield_tapped` share the existing
  batch entry path for creatures and lands from graveyard/exile;
  `tap_skip_untap` delegates to the existing skip-untap state.
  Pure `if_live` narrowing is scoped; persistent object-valued locals
  across decisions are still deliberately rejected.

The durable continuation now also holds a typed event binding and the
source's last-known facts. The source facts refresh on departure even
when a choice is suspended (e.g. sacrifice the originating creature),
and the event's exact revision survives a decision. Native ABI 39 adds
11 words to the continuation image. Rebuild consumers; old snapshot
bytes and existing model inputs are not a compatibility target. Graph
features already describe the new operators, but the new neural
projection is not yet installed in the native agent.

The adapter converts 389/406 predecoded bodies (R1-F 364/406) on the
same legacy + C65 selected corpus. It removes 25 of the original 42
blocked bodies, leaving 17 in six primary blocker categories. The
overall set audit is unchanged: the schema-9 decoder and production
installed tables have not been replaced by R1. A semantic translation
is not a complete card or proof of its rules correctness. This stage
does not install new production cards or assert that all translated
bodies have behavioral parity.

## R1-H checkpoint: target sets, paid operands and characteristic layers

The remaining 17 decoded ability bodies can now be lowered into the same
typed semantic IR. This is a closure of the **predecoded-body migration**,
not the full draft corpus:

* `target: "optional_object"` exposes a nullable object reference.
  An independently meaningful prefix can resolve when the player chose no
  target; if every actually chosen target became illegal, the spell does
  not resolve. `second_target: "object"` describes a second nullable
  binding, whose legality is checked separately.
* `target: "object_range"` introduces the `TARGETS` selector domain.
  The native cast menu collects distinct targets; the semantic query reads
  the legal incarnation-qualified subset at resolution. One program runs
  once, not once per target. Range programs currently cannot suspend.
* `damage` can accept a typed `from` reference. This invokes the same
  native packet, prevention, damage attribution, death and lifelink paths,
  using the chosen creature as the damage source.
* `payment_x` and `payment_bonus` read the chosen native payment form,
  never a recomputed affordability estimate. A suspended continuation
  retains the exact payment key; the snapshot validator checks its form.
* `distinct_count` folds an integer expression over a filtered selector,
  counting unique values without allocating a heap collection. The
  legacy source-color land-count expression intentionally retains the
  old native query's semantics.
* `apply_layers` compiles a typed characteristic-layer program to the
  existing layer engine, including dependency tags, ordered P/T operations,
  keyword changes and dynamic type selectors. The admitted duration is
  until cleanup; arbitrary continuous conditions and durations are not
  silently approximated.

Native ABI 40 adds three words to the suspended semantic continuation
(second target, its revision, and payment). Graph version 3 includes the
second target binding and typed operands; existing models are not usable
as the new graph encoder. No production table is rewritten.

The unchanged legacy + C65 selected input has 478 definitions and 406
program bodies in 360 distinct definitions. All 406 compile; no body
migration blocker remains in this input. The separate schema-9 draft
audit remains 1119 records, 417 strict classification passes, 680 decode
blockers, 15 rule-lowering blockers and 7 neural-classification blockers.
There are 241 distinct primary diagnostic types across those 702 blocked
records. The next integration checkpoint must replace the draft front end
and complete full-definition linking, rather than count body translation
as card admission. The semantic graph is not yet a production neural
encoder, and individual translated game semantics still require testing.

## R1-I — link complete decoded native card definitions

The staged schema-9 catalog is still the authoritative source of card metadata,
target declarations, costs, trigger registration, continuous and replacement
rules. R1-I replaces *every migrated executable body* in that catalog with
its schema-10 semantic program, rather than building a disconnected ability
module. Static-only definitions, mana abilities and native wrapper metadata
remain unchanged. Card IDs and order are checked against both the installed
legacy catalog and the ordered selected batch.

The linker rejects missing, extra, duplicate or aliased role mappings before
generating code. The C++ constexpr link validates the actual owning wrapper's
target and event bindings, payment context and support for suspension. Bodies
are assigned by card kind and role, not by regex rewriting generated C++.
A single typed module produces both executable bytecode and the semantic graph
with card-to-role-to-program associations. This is a migration bridge; direct
schema-10 whole-card authoring and graph neural tensors are not implemented yet.

To test this checkpoint on Windows, from the main checkout:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File Cards/tools/rules_ir/validate_r1_linked.ps1
```

Optionally pass `-Definitions Cards/artifacts/<prior-run>/merged/selected_definitions.json`
to reuse an already validated C65 selected batch and skip its full regression.
A fresh, isolated artifact directory contains both builds (one using reference
bodies, one using the linked catalog), the output graph, a role manifest,
per-scenario CSVs, the strict differential report and the entire corpus audit.
The main build defaults to `CARDS_R1_LINKED_CATALOG=OFF`; the option requires
the staged generated overlay, and this experimental build rejects loading
legacy pooled model weights via its file loader. Do not copy any of the staged
tables to the live catalog or train against legacy tensor recipes.

At the C65 checkpoint the complete linked catalog has 478 definitions
(454 deck-eligible, 24 tokens), of which 360 have executable bodies and
406 bodies link (89 spell, 253 trigger, 54 activation, 10 mode).
The body-migration blocker count is zero. This does not imply full compliance
of the original authored definitions or coverage of every gameplay path.

The differential probe uses legal public source actions, representative
targets and payments, spell-counter contexts, death triggers, deterministic
resolution choices, snapshot reimport, recomputed hash and undo checks.
It is intentionally bounded, not exhaustive. Missing source actions are
reported separately. Shared failures are errors in the main comparison, not
treated as successful parity. An isolated diagnostic with artificially imported
orphan tokens can still reproduce a shared reference/linked snapshot hash
failure after consumption; it is not included in the reachable-producer probe.
The position layout can also exceed the former 16-bit undo index when wide
target ranges coexist with token capacity; the journal now uses a 32-bit
index while keeping its eight-byte entry size. No performance benchmark is
claimed for the linked catalog.

The corpus decoder is unchanged at this checkpoint, so its independent
missing-decoding CSV is still required: ability linking is not a new
set-admission mechanism.

### R1-J: event subscriptions and observed objects

Death and attack subscriptions now share the existing pending-trigger queue and
match the observed object independently of a resolution binding (for an attack,
the binding can still be its defender). Death predicates are evaluated before
the zone move, rather than after a graveyard incarnation loses its properties.
Fixed scope subscriptions accept printed colors, supported type/subtype tests,
non-token tests and creature power; the declared-attack-group subscription can
test a positive minimum count. A controller's creature-death subscription on
a creature can be partitioned into self and other deaths only when no shared
frequency/binding is present. The damage-history subscription reuses the native
per-source damage tracking. This does not introduce a new arbitrary event
history language.

`SELF_TAPPED` (alias `SELF_BECOMES_TAPPED`) observes an untapped-to-tapped
transition on an existing battlefield object. The same transition helper is used
for costs, combat, mana payment, targeted/group commands and R1 semantic
commands. Entry tapped and a repeating tap of an already tapped permanent do
not independently generate the event. Filters here are deliberately not
arbitrary expressions; unsupported scopes/frequency combinations fail closed.
Legacy neural tables still use explicit lossy projections and are not the
new trained graph encoder.

Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File Cards/tools/rules_ir/validate_r1_linked.ps1 -EventProbes`
from the native checkout. The real selected catalog is staged separately from
the two synthetic event fixtures; the latter are enabled only in the probe
build. This assumes the complete selected corpus (not a custom subset).
No generated production catalog is installed by validation.

## Runtime-first catalog admission (R1-S)

A new JSON definition no longer needs a legacy neural witness in the
runtime-only pipeline. Screening verifies native lowering, independently
translatable semantic bodies, and token dependencies; merging checks the same
mechanical identity agreement and prior order as the legacy path.

From the native repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File Cards/tools/rules_ir/validate_r1_linked.ps1 `
    -RuntimeOnly -EventProbes
```

This stages all three authored sets, compiles the reference and linked native
variants, compares public action and hash/undo outcomes, runs the event and
runtime-only behavior probes, and writes a runtime-specific blocker audit.
Add `-BuildPlayable` to also build the native console executable from the
real staged catalog (without synthetic probe cards), in the run artifact directory.
This leaves the checked-in generated catalog unchanged.
Individual steps can use the `--runtime-only` switch on
`stage_native_catalog.py --screen-set`, `--merge-screened`,
`stage_r1_catalog.py --definitions`, and `audit_native_catalog.py`.

Runtime artifacts include an explicit `CARDS_RUNTIME_ONLY_CATALOG` marker.
The old feature tables contain alignment sentinels for newly staged identities,
not usable neural features. Model loading and pooled feature extraction are
disabled; setup does not construct a fictitious deck-profile projection.
`cards_catalog_legacy_projection_available()` returns zero. This marker is
detected even outside the CMake workflow. Do not copy these tables into the
authoritative catalog or create training data/checkpoints from them. The
ordinary compiler and the production baseline are unchanged by staging.

General predicates in this revision include player-target life, numeric
controller/opponent life gained and lost, false as well as true attack history,
and a shared creature power sum over battlefield selectors. These are native
typed rules as well as semantic graph expressions, not per-card callbacks.
The power-sum comparison is prohibited for static derived-stat conditions to
avoid recursive characteristic calculations. Bound player life requires a
player target. Arbitrary operation-result and choice bindings remain a
separate problem; unsupported programs still fail closed.

### R1-T: bound operation results and active runtime catalog

`store_result` on synchronous `DRAW` and `LOSE_LIFE` binds a local integer
representing the observed effect, not its requested amount. A false command
condition binds zero. Later commands may use `RESULT` operands or named
`RESULT_EQ`, `RESULT_LT`, `RESULT_COUNT_GE`, `RESULT_TRUE`, `RESULT_FALSE`,
`RESULT_EMPTY` predicates in the same fixed program. Forward references,
unused names, multi-recipient producers, and cross-choice lifetimes are rejected.
`any_subtypes` in count selectors denotes a disjunction; `exclude_self` is
normalized to source exclusion. A bounded library search may return one chosen
tapped land and untap that exact result after the shuffle if a controller land
count threshold is met. This last form is a narrow reviewed lowering, not yet
an arbitrary post-search object continuation.

To build and activate the full fixture-free runtime catalog from the repository
root on Windows (the original generated tables stay as the immutable compiler
baseline, and old neural models remain disabled):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File Cards/tools/rules_ir/validate_r1_linked.ps1 -RuntimeOnly -EventProbes -BuildPlayable -ActivateRuntime
$Runtime = Get-Content Cards/artifacts/active-runtime.json -Raw | ConvertFrom-Json
& $Runtime.executable --auto --decks path/to/deck-a.txt path/to/deck-b.txt --search modular --worlds 0
```

Activation is explicit and happens only after the two native variants, event
probes, whole-corpus audit, fixture-free executable and expanded-card smoke
match all pass. The active manifest records the executable hash and validation
paths. It does not replace the ordinary legacy CMake build or claim neural
training readiness. Retain the referenced run directory while it is active.

### R1-U: composable card target predicates

Schema 9 authoring supports an `any_of` selector on the existing battlefield
permanent binding. This is a bounded disjunction of independently validated
type/creature characteristic clauses, combined with any common predicates
using AND. Each clause specifies one or several permanent kinds; power,
toughness and keyword restrictions require a creature-only clause. For example:

```json
{"target":"PERMANENT","target_filter":{"any_of":[{"kind":"ARTIFACT"},{"kind":"CREATURE","minimum_toughness":5}]},"commands":[{"op":"DESTROY"}]}
```

This lowers to immutable target metadata (not a new operation or per-card
recipe). The same native matcher handles menu generation and target
revalidation. Stack spell targets can combine `any_colors` with existing
kind, subtype and mana-value predicates. The filter uses the current
definition's color mask and matches any listed color. Colorless mana itself
is not implemented by this change.

Ordinary modal programs reuse the same target lowering, including relation
and creature characteristic filters; mode/target bindings remain distinct.
Suspending or X-dependent modal continuations still require their own
execution support. Native-only runtime admission does not require the
legacy neural recipes; the old neural classifier fails closed rather than
dropping the new constraints.

Explicit one-card discard additional cast costs, fixed increased damage
from an optional mana payment, and unconditional additive controller
life-gain replacements are normalized only when the complete authored
form matches an existing primitive. Auras can reuse ordinary battlefield
activations for returning themselves to their owner's hand. Other
activation shapes are not automatically admitted on Auras.

Use `validate_r1_linked.ps1 -RuntimeOnly -EventProbes -BuildPlayable
-ActivateRuntime` for the whole-corpus integration gate. The selector
unit tests run as part of this script; the event probe checks legal menus,
resolving modes, color-filtered counterspells, additional-cost timing, Aura
detachment and hash/undo on both the reference and linked native builds.

### R1-V: independent spell target bindings and paid scalar operands

A two-slot creature program may declare each slot with a name, relation and
fixed cardinality. The first is required; the second may be optional and may
declare `distinct_from` the first. Each synchronous instruction chooses the
binding it consumes. Two-object damage and fight consume both bindings, while
a counter or stat adjustment can operate on just one. If every selected
binding has become illegal, the spell does not resolve; otherwise only
instructions with the required live bindings execute. The semantic compiler
and native reference share these contracts, including object revisions.

`{"mana_variable":"X"}` is a paid scalar operand for synchronous X-cost
spell programs. It composes with the existing named observed-result binding
(`store_result` / `RESULT`) and with both power and toughness adjustments.
The compiler rejects it in programs that can lose the payment during a
suspension, and in fixed-cost spells. The old neural projection rejects the
new shapes; the runtime-only semantic catalog can execute them. The
semantic graph retains the independent binding and payment expression for
future neural training.
