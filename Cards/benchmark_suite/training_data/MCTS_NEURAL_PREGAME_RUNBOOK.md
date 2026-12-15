# P1.3b: neural pregame and strict self-play collection

Base commit: `830a1dc0adc67e032511b53fe4def70c3f94ed4a`.

This patch adds opt-in Schema 5 flag 64 (pregame), preserving the weight layout. The
strict native match dispatch uses information-set search for starter, mulligan and
bottom choices when that flag is present. Older model flags retain legacy opening
behavior. The encoder represents public setup state and the viewer's own ordered
bottom selections; the information view tracks setup transitions during opening
search. No new strategic heuristic is introduced in pregame.

Run `benchmark_neural_pregame.py prepare --model <compound.pv> --output <opening.pv>`.
This changes only the header; the new inputs are **untrained**. Build the native
DLL and run `cards_priority_test.exe --check-pregame-model <compound.pv> <opening.pv>`.
The ordinary C++ regression suite should also pass.

Run `benchmark_neural_pregame.py probe --library <dll> --model <compound.pv>
--pregame-model <opening.pv> --output <new directory> --iterations 32
--pairs-per-matchup 1 --require-clean`. Repeat at 128 iterations and two pairs per
matchup with a fresh directory. There are 40/80 mirrored-assignment games plus
one both-neural control. Ranked is the default in both seats, isolating the opening
change. Atomic and sampled modes are experimental and can be selected explicitly.
Inspect `summary.json` and `games.jsonl`. Do not promote the migrated model by
win rate; the input semantics are new and its weights are not fitted to them.

For data collection, use Schema 5 `puct-final-bounded` self-play with the migrated
teacher and `--strict-neural --skip-untap-features --compound-move-features
--pregame-features --candidate-mode ranked`. Preserve the previous stack-context
and other feature settings. Start with one training and one validation game per
matchup. `audit-data --data <dataset directory> --output <audit.json>` checks that
opening policy rows and the dedicated opening reservoir survive collection.
The existing policy root eligibility rules still apply. The opening reservoir
keeps at most four additional searched roots per seat, deduplicated against the
existing reservoirs. `sample_buckets` bit 9 marks these retained roots.

`learn_native.py` forwards these options. New experimental search collection
requires `--latest-self-play`; promotion through the existing legacy arena is
blocked. Existing arena dispatch is intentionally not changed in this patch.
Do not launch a large generation run until neural compound proposals, Gumbel
search and improved policy targets are implemented and audited. New model flags
and non-default candidate mode are recorded in collection/replay provenance.

Native regression tests and live matches must run against the full repository.
Python header and diagnostic tests alone do not establish native correctness.
