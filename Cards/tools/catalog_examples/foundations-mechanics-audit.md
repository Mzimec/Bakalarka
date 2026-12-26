# Catalog-17: Foundations mechanical coverage audit

Date: 2026-12-26. Scope: mechanics and reusable engine capabilities, not a
card-by-card reconstruction or a count of implemented cards in a commercial
set.

## Baselines

- Native repository: [Mzimec/Bakalarka main, 7cd8787](https://github.com/Mzimec/Bakalarka/tree/7cd8787eb819ed37ceb2917e9616822b51e3c968).
- Python reference: [Mzimec/Bakalarka python, 2af76ea](https://github.com/Mzimec/Bakalarka/tree/2af76ea27aaccf79841685b7693187e274a1409a).
- Authored input schema: 3. Catalog-15 validated 124 authored definitions
  on top of the original 113. Catalog-16b validated a temporary 337-definition
  capacity test; it did not install those temporary definitions.
- The current native source contains the widened uint16_t roster identity
  storage. Do not change numeric identities or neural feature dimensions
  merely to add mechanics.

Set-level sources (official Wizards articles, viewed 2026-12-26):

- [Foundations mechanics](https://magic.wizards.com/en/news/feature/foundations-mechanics)
- [Foundations release notes](https://magic.wizards.com/en/news/feature/foundations-release-notes)
- [Foundations design overview](https://magic.wizards.com/en/news/making-magic/starting-with-a-good-foundations-part-2)

The design overview identifies seven returning mechanic families. Release notes
and mechanics article supply broad semantic and combat requirements. This
audit uses them to define generic capability targets, not to serialize their
individual published card descriptions.

## Evidence and status convention

- **Authorable:** a structured authored input exists and can be screened by
  the current pipeline; still requires a runtime case for each new definition.
- **Adapter gap:** a substantial native primitive already exists, but the
  JSON, reference IR, lowering, or model witness path does not expose it.
- **Partial:** existing machinery is helpful but the complete semantics
  require native changes.
- **Unverified:** no end-to-end conclusion from static inspection.
- No new native build, reference execution, or inference run was performed
  for this audit. Findings below are source inspection, not a runtime pass.

## 1. Returning mechanic families

| Family | Native evidence | Authoring and reference gap | Verdict |
| --- | --- | --- | --- |
| Prowess / noncreature-cast responses | Event::noncreature_cast, controller-filtered cast_sources, finish_cast(), Op::modify_self | Reference Event only contains SELF_ENTERS and SELF_DIES; the Python SpellCastCondition lacks a noncreature filter; the loader and trigger lowering restrict trigger programs to untargeted DRAW/GAIN_LIFE | Adapter gap; extend generic event filtering, self modifiers, reference and encoder paths |
| Landfall / land-entry responses | Central move_card/apply_zone_batch/notify_zone_move path; entry notification currently invokes capture_creature_entered() only for creatures | No land-entry subscription or authored land-entry event. Reference zone-entry conditions provide a possible reusable hook | Partial; add land entry notification after replacement and actual zone movement |
| Raid / attack history | finish_declaration() detects nonempty declarations; own_attack_group/attacks events exist; end_step subscription exists | had_attackers is cleared by reset_combat(), so it is not a turn-history bit; requires_attacker tests current combat rather than a past declaration | Partial; persist controller-scoped declared-attack history through end step |
| Morbid / death history | capture_deaths() receives actual battlefield-to-graveyard creature deaths, with batch handling and replacement machinery | No turn-wide death-history field or predicate; the existing death event is not a historical condition | Partial; record actual creature deaths after replacement and before losing source facts |
| Threshold / graveyard size | Graveyard-zone masks and scoped count operations exist; general RulePredicate and command conditions exist | PredicateField has no controller-graveyard-size field; Trigger has limited hardcoded conditions, not general intervening predicates; static conditions also need support | Partial; extend predicate and trigger checking, then continuous modifiers |
| Kicker / optional added cost | PaymentForm and effect_bonus; reference Kicker and compiler lowering for a fixed base price and a scalar DAMAGE/ADJUST_STATS bonus | No authored kicker input; existing lowering excludes permanent, multi-command and generalized conditional kicker effects; full entity action recipes for additional payments are not established by Catalog-15 | Partial; start by exposing narrow verified IR subset, then add generic paid-cost conditions |
| Flashback / alternate-zone casting | Definition.cast_zones, zone_casts masks, cast_origin(), hand/graveyard/exile permissions | Alternative zone permission does not select a zone-specific payment or record an exit replacement. resolve_top(), run_spell_program() and counter resolution use ordinary graveyard destinations | Partial; payment provenance and stack-exit replacement needed for all exits |

Evidence paths in native revision:

- [rules/card_rules.hpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/card_rules.hpp#L47-L152):
  keyword flags, 15 event kinds, operation kinds, predicate fields.
- [rules/card_rules.hpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/card_rules.hpp#L217-L429):
  triggers, payments, activations, continuous effects and cast zones.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L662-L796):
  batched moves and death collection.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L920-L928):
  battlefield entry notifications.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L1229-L1318):
  trigger subscriptions, controller filtering and existing event conditions.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L1616-L1653):
  rule predicate evaluation.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L1743-L1763):
  cast commitment and cast event.
- [rules/effects.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/effects.cpp#L1980-L2131):
  stack resolution and program termination.
- [rules/combat.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/combat.cpp#L137-L167):
  declaration completion and attack events.
- [rules/combat.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/combat.cpp#L488-L503):
  combat state clearing.
- [engine/turn.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/engine/turn.cpp#L65-L75):
  end step.
- [engine/turn.cpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/engine/turn.cpp#L190-L205):
  resetting existing turn-local state.
- [engine/priority_state.hpp](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/engine/priority_state.hpp#L858-L895):
  legal cast enumeration and alternate zones.

Evidence paths in Python revision:

- [game/cards/rule_catalog.py](https://github.com/Mzimec/Bakalarka/blob/2af76ea27aaccf79841685b7693187e274a1409a/Cards/game/cards/rule_catalog.py#L12-L95):
  narrow Op, Event and PredicateField enums.
- [game/cards/rule_catalog.py](https://github.com/Mzimec/Bakalarka/blob/2af76ea27aaccf79841685b7693187e274a1409a/Cards/game/cards/rule_catalog.py#L166-L237):
  structured programs, costs and card definitions.
- [game/cards/control_cards.py](https://github.com/Mzimec/Bakalarka/blob/2af76ea27aaccf79841685b7693187e274a1409a/Cards/game/cards/control_cards.py#L333-L398):
  reference trigger, cast zone and kicker lowering.
- [game/game_actions/triggers/trigger_condition.py](https://github.com/Mzimec/Bakalarka/blob/2af76ea27aaccf79841685b7693187e274a1409a/Cards/game/game_actions/triggers/trigger_condition.py#L235-L306):
  general step and spell-cast conditions.
- [native/tools/catalog/generate_rule_catalog.py](https://github.com/Mzimec/Bakalarka/blob/2af76ea27aaccf79841685b7693187e274a1409a/Cards/native/tools/catalog/generate_rule_catalog.py#L265-L433):
  supported card types, activation/trigger lowering, restricted kicker and cast zones.

## 2. General capability families

These are high-leverage gaps across ordinary card archetypes and future sets.
No precise count of published cards is inferred.

| Capability | Current layer status | Next extension |
| --- | --- | --- |
| Static keyword creatures, colored costs, simple targeted damage/removal, simple draw/life/scry | Authored schema and previously validated research cases | Reuse existing converter; don't rewrite |
| Variable-cost and choose-one spells | Authored subset with explicit entity policy; limited legal action recipes | Add each additional target/command pattern with witnesses and separate semantic tests |
| More than one activated/triggered ability | Native and reference list structures exist, schema restricts each to one | Per-ability witness indexing; respect packed trigger ID reservation and encoder bundle limits |
| Triggered life gain, attack/step reactions, other entries/deaths | Native subscriptions and commands exist; reference and JSON lack most events | Add typed events and generic bindings, with controller/source filters and runtime tests |
| Counters and temporary modifiers | Native +1/+1 counter and layer operations exist; JSON supports temporary stat adjustments only | Expose narrowly typed counter and layer operations; distinguish counter bookkeeping from durations |
| Generic permanent types | Native supports basic lands, some artifacts, auras and non-aura enchantments; reference shared compiler handles creature/instant/sorcery only | General permanent metadata and entry behavior; validate type encoding and target legality |
| Tokens, removal, zone transfers | Native create_tokens, move_target, return_dead_source, group effects, etc.; authored subset is narrow | Parameterized token identity and zone/ownership filters, slot capacity, token lifecycle |
| Costs and choices | Some native tap, subtype sacrifice, discard and payment forms; authored activation only mana and single command | Composable payment intents, legal generation/atomic payment, source and alternate-cost constraints |
| Continuous/replacement effects | Native StaticRule, LayerProgram and replacement system; reference has layer IR; authored subset lacks general layers/predicates | Typed selectors and conditions; verify dependencies, durations, re-evaluation and cache keys |
| Equipment, planeswalker and distinct counters | Some metadata or existing attachments are not proof of these full rule systems | Separate design/audit; no claim of support from enum names |

Specific converter limits worth fixing before broad authoring:

- `Cards/tools/catalog_input.py`: only CREATURE/INSTANT/SORCERY, narrow
  operations/targets, one activated and one triggered ability, and two
  permitted trigger events. Untargeted ADJUST_STATS is activation-only.
- `Cards/tools/catalog_fixed_witnesses.py`: one activation target indexed
  by card and role; `collect()` expects one ability key. Merely lifting the
  input limit would make multi-ability targeting ambiguous.
- `Cards/native/rules/card_rules.hpp`: first_granted_ability is 8;
  `engine/priority_state.hpp` packs ability indices into five bits and
  resolves granted trigger indices separately. Do not accept arbitrary
  multi-trigger counts.
- Python `generate_entity_catalog.py` has a four-trigger-bundle assertion
  and separately compiles action recipes. More expressive rules do not
  automatically imply neural compatibility.
- The C16b identity boundary validates definition capacity, not any of these
  new mechanics; image size and per-position slot capacity are separate.

## 3. Combat change

The 2024 combat rule change removed the requirement to fix an assignment
order before dealing damage. Native
[begin_damage() and minimum_damage_to_current_blocker()](https://github.com/Mzimec/Bakalarka/blob/7cd8787eb819ed37ceb2917e9616822b51e3c968/Cards/native/rules/combat.cpp#L207-L251)
already choose amounts during the damage step. Ordinary blockers impose no
minimum assignment at each choice; the final trample allocation requires
lethal assignments before excess goes to the defending player. This is
strong evidence that a basic multi-blocker assignment rewrite is unnecessary.

Still add or locate targeted regressions:
- nontrampling attacker may assign all damage to the later blocker alone;
- split damage may be nonlethal to both;
- trample cannot leak damage when an earlier blocker lacks lethal assignment;
- deathtouch and already-marked damage affect the lethal amount;
- first/double strike use live survivors and correct remaining power.
This audit has not executed these cases or proved arbitrary multiplayer or
multiple-attacker blocking support.

## 4. Recommended implementation order

Order chosen by reuse and dependency structure, not card count or competitive
importance.

### C18: Generic trigger/event expansion (minimum native changes)

- Extend JSON/IR/lowering for controller-filtered cast events, life-gain
  events, upkeep/end-step and self-attack events where a matching reference
  condition can be built.
- Expose self transient modifiers and +1/+1 counter operations in triggers
  using existing native instructions. Extend only combinations with correct
  semantics in both reference and native.
- Prove that land play does not count as a cast, creature spells are excluded
  from noncreature filters including artifact creatures, opponent casts do
  not trigger controller-only subscriptions, and countered spells still
  count as cast. Triggered modifications expire correctly.
- Separate mana-cost activations from triggered instructions. Do not just
  add enum values or copy specialized native rule definitions.

### C19: Common predicates, turn history and land entry

- Generic turn-history predicates for declared attacks and actual creature
  deaths; retain state across combat, reset at the turn boundary.
- Graveyard cardinality via current zone/owner masks rather than a redundant
  cached count unless measured evidence favors it.
- General trigger predicate checked at capture and resolution for intervening
  conditions; distinguish from conditions evaluated only during resolution.
- Land-entry dispatch through the post-replacement zone-move notification,
  not just the play-land action. A group move must produce per-entry events
  against the correct simultaneous result.
- Tests: removed attackers remain in history, put-into-combat objects do not
  count as declarations, graveyard exile changes the live predicate, exile
  replacements do not create false death history, history resets on the next
  turn, playing/moving multiple lands generates the expected events.

### C20: Generic permanent, token and cost authoring

- Expand typed permanent metadata, reusable token references and lifecycle,
  +1/+1 counters, supported continuous effects and target constraints.
- Need a real artifact/enchantment/land witness where appropriate, not a
  fabricated semantic action. Cover capacity exhaustion explicitly.
- Then support a narrowly scoped additional-cost option based on existing
  PaymentForm. Extend to generalized additional effects only when paid-cost
  provenance is represented and tested.
- Test activation with tapping/sacrifice and payment atomicity, paid and
  unpaid paths, no extra costs on the default path, and stable undo.

### C21: Alternative-zone casting / stack-exit permissions

- Add per-origin cost and origin-aware stack lifecycle.
- Include normal resolution, counter, illegal targets, suspended sequences,
  and other stack departures. Distinguish hand casts from graveyard casts.
- Check normal timing and printed mana value; ensure a legal menu and
  semantic inference distinguish supported alternatives.
- Do not use blanket cast_zones as a shortcut for the full mechanic.

Once these are supported, proceed with more complex attachments,
card-selection/sacrifice programs, static rules, and additional families
according to demand from authored/authorized inputs.

## 5. Acceptance gates for the implementation patches

1. Original baseline regenerates bit-identically where existing rule behavior
   has not intentionally changed. No reordering appended batches.
2. Run `python -m unittest discover -s Cards/tools -p "test_*.py" -v`.
3. Screen and stage using ordered manifest and capability checks; no automatic
   installation of staged catalogs.
4. Existing Catalog-15 cases remain covered (124 required) plus at least one
   positive and one relevant negative/boundary test for each new mechanic.
5. Native Release build and CTest; test public image import/export, undo,
   and clone/determinization when new state is added. Revisit cache/information
   key compatibility and all feature readers for new future-relevant state.
6. Semantic entity model dimensions and catalog identity order remain stable
   unless an explicit schema migration is selected. Verify full legal-menu
   inference for new choices, not just model loading.
7. For features with no faithful existing encoding, mark them unsupported or
   explicitly lossy and measure the limitation; never equate runtime support
   with neural readiness.
8. Compare search speed and position-copy footprint against the prior build
   when adding state or event dispatch. Prefer opt-in layout storage and
   subscription masks where compatible with source/state semantics.

The current audit is a plan and source-level gap analysis. It adds no cards,
does not change native execution or model features, and requires no rebuild
on its own.
