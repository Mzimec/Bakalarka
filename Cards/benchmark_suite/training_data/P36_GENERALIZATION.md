# P36 — clean held-deck representation and transfer pilot

Protocol fixed before collecting P36 data. P35 showed that the cost and benefit
of representations must be measured in the arena, not simply by validation MSE.
This pilot uses a deliberately different, non-learned teacher and new random
initialization. P34/P35 models cannot be used as initial weights or teachers:
they have already seen all five starter decks.

## Design (default first fold: red)

- Train and validation: six pairings of four retained decks only. All four
  pairings involving the held deck are withheld. Independently collect a final
  retained-deck test and a held-deck test only after freezing checkpoints.
- 32 train and 8 validation games per retained matchup, 12 test games per
  matchup in each test distribution. Repeat identical schedules for each of
  three encoders. 1,080 collection games total; no replacement games for caps.
- Labels: the same non-learned UCT-uniform-mana teacher (no pretrained model),
  4 worlds / 128 trajectories / depth 12 / settlement 8, turn limit 80,
  decision limit 8000, closed lists. The existing native rollout, mana and
  search-limit conventions remain in force; this is a non-neural teacher,
  not a claim that the entire engine is devoid of heuristics.
- Mask capped terminal values; retain valid search-policy labels. No invented
  winner for a capped game. No teacher-value regression, replay, warm-start,
  completed-Q, or other training targets in this controlled experiment.
- Three identical Schema 5 model architectures (hidden 32, entity-mean stack,
  mean relation/entity pooling): six fixed epochs, same initialization seed,
  same batch order, optimizer settings and training rows. Select each best
  checkpoint only on retained validation CE + terminal MSE.
- Distinct seed ranges for fit/seen/held/arena, compare exact label and match
  work hashes between representations. Archive roster IDs and hashes.
  No held-deck labels or observations may reach the fit.
- Held-out definitions are those in the held roster and absent from the union
  of all retained rosters. Inspect actual ID-mode rows and action bundles for
  leakage, including any generated definitions. Report exposure to exclusive
  nonbasic cards separately (not merely the held deck's basic land).
  Catalog rules/features are available for known and unseen cards at inference;
  the restriction is on learned exposure, not knowing game rules.
- Arena: direct paired local vs identity and context vs local, in both
  value-only UCT and full PUCT. Five pairs per matchup, shared seed/starter and
  swapped seats, seen/held disjoint. 400 games total. Report invalid inference,
  CPU cost and pessimistic/optimistic score bounds for capped games.

## Representations

1. **Identity** (flags=247 on export): collision-free one-hot definition ID
   in the static semantic branch for cards, ability entities, stack items and
   cast/activation actions. Generic/empty semantic arguments, not card effect
   semantic descriptors. Shared typed numeric card stats, subtypes, public
   history, legal action geometry, ability-entity counts, ordinary relations
   and stack context remain. No derived deck/live profiles. The one-hot
   projection has the same tensor dimensions as the semantic projection.
2. **Local** (flags=119): replace the ID branch with the original structured
   semantic bundles (including static argument descriptors); otherwise the
   same shared representation, still no derived deck/live profiles.
3. **Context** (flags=113): same semantics as local; re-enable derived
   deck-conditioned and live tactical context, including requirement relations
   and action context. This ablation jointly changes deck and live features,
   not each subcomponent individually.

The ID lane is a card-identity **semantic-branch** baseline, not a pure
name-only model: we retain numeric and graph features to avoid turning the
comparison into different game abstractions. Any held identity one-hot
columns have no held-card-specific training examples. Static card semantics
are a rules-derived inductive bias, not evidence of human-strength general play.

## Predeclared metrics and interpretation

Primary comparisons:
- local vs identity on held-out nonbasic-exposed states: game-weighted terminal
  value MSE and policy KL to the UCT visit distribution. Positive paired delta
  means the local representation has lower error. Report descriptive 95%
  stratified bootstrap intervals resampling complete games within matchup.
- context vs local on the same exposure-conditioned data: additional context
  contribution. Report all test states as a complementary nonconditioned
  measure.
- Held-deck value-only arena: local vs identity; full vs local context
  comparisons in value-only and full PUCT are secondary. A positive practical
  strength signal needs a lower complete-pair bootstrap endpoint above 0.5
  and a lower all-game bound above 0.5. Report uncertainty rather than
  declare parity from inconclusive results.

Same-seed comparisons share labels and initial conditions, not all later
sampled worlds if chosen moves diverge. Different deck distributions can differ
in intrinsic difficulty; seen-to-held absolute gaps are descriptive, not
causal estimates of forgetting. This first fold establishes feasibility;
repeat on independently predeclared folds/seeds and with a stronger clean
teacher before broad novelty or generalization claims. Do not select/train
weights using the held test and then report that same test as untouched.

## Commands

Use the new P36 native DLL (the identity flag is intentionally rejected by
older DLLs). Run benchmark_generalization.py --library DLL --output DIR
--phase all, or the phases collect, fit, test, arena individually with the
same arguments. Restore incomplete work with the same locked configuration.
The driver refuses changed data or weights. A different fold or smaller
smoke run needs its own output directory and seed.

Artifacts: p36-config.json, fit-audit.json, frozen-models.json,
p36-test-summary.json, p36-arena-summary.json. Report all completed outcomes,
including negative results. Test prediction errors are game-weighted; fitting
uses the unchanged existing per-position training objective.
