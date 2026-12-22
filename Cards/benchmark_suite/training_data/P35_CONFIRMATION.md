# P35 — frozen-model confirmation protocol

Status: specified before the P35 match results are observed. P34 is exploratory
evidence, not independent confirmation. The unit of resampling is a seed with
both seats exchanged, stratified by the ten fixed deck matchups.

## Questions

1. **Value repair (primary).** Does teacher-value distillation recover search
   strength versus the original student, with policy inference disabled on
   both sides? Confirm P34a and P34c independently against the same fixed
   teacher. A positive result requires a valid teacher mirror and a positive lower endpoint of the
   descriptive paired 95% bootstrap interval for improvement over the original
   and a positive worst-case improvement bound including all capped games.
   This is a practical gate, not a simultaneous significance test. Parity
   with the teacher or superiority to P34a needs separate evidence.
2. **Value-target and representation ablations (secondary).** P34b vs
   P34a compares root+leaf distillation with root-only distillation, holding
   the frozen state representation and trainable layers fixed. P34c vs P34b
   compares adding the state projection to the trainable parameters, holding
   root+leaf targets fixed. P34c vs P34a alone does not isolate either factor.
3. **Policy integration (secondary).** Does switching a fixed student from
   value-only UCT to policy-guided PUCT help versus the same value-only teacher?
   Compare complete search systems in full-vs-full lanes too. This tests the
   contribution of policy-guided search, not pure policy accuracy. P34a has
   frozen state and policy weights; P34c has frozen policy weights but changed
   shared state features, so unchanged policy weights do not guarantee
   unchanged logits.
4. **Strict neural-macro inference (secondary).** Can the repaired models
   play without rejected inference or heuristic prior/value fallback in
   strict PUCT mode, and how does neural-macro compare to ranked proposals
   against a fixed strict neural-macro teacher? This tests inference, not
   the completed-Q training target. Ranked proposal generation is not a
   heuristic-free search space.

## Fixed design

- P34 library, original student, teacher and refitted exports verified against
  the P34 fit manifest; byte-level audit for the refit parameter intervals.
- Same closed/open list setting, budget, limits and candidate settings as the
  archived P34 experiment. Default P35 seed 4200001400; all used seeds must
  be disjoint from P34 train, validation and arena.
- Value: 10 pairs/matchup per original/A/B/C; two pairs/matchup teacher mirror.
- Policy: 4 pairs/matchup per full/full original/A/C and full/value A/C/teacher.
- Strict: 2 pairs/matchup per macro/macro original/A/C, and ranked/macro A/C.
- Total 1,520 individual games. Smaller pilots use a separate output directory
  and should not be pooled with or treated as this confirmation.
- Keep the sample sizes, seed and candidates fixed. Match records and the
  experiment identity are saved; no retraining on arena games.
- Report all outcomes, paired complete-case score, capped-outcome score bounds,
  work, CPU time, and matched-score deltas. A cap is not a draw or assigned
  to a winner. Inference rejection invalidates the lane rather than becoming
  a loss. The identical-model mirror is an implementation control.
- The bootstrap is descriptive; secondary comparisons are exploratory.
  Identical random seed is a common starting condition, not an assurance of
  identical later sampled worlds after trajectories diverge.

## Scope

Positive P35 results justify evaluating transfer to withheld cards/decks and
training with the chosen architecture on newly collected data. They do not
establish transfer, isolation of individual completed-Q effects, a successful
self-play improvement loop, or world-first research novelty. Those require
separate experiments (and for novelty, comparison with prior work).
