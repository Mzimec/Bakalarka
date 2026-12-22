# P48 — isolate the opening from postgame search

P47's timed arena showed opening-search counts of roughly 28–34 per game
for expansion profiles versus 1–2 for full-memo. The London setup loops
through keep/mulligan and bottom decisions, so this is strong evidence of
excessive redraws, not yet a measurement of actual mulligan counts.

## Controlled experiment

`benchmark_timed_search.py --opening-iterations 512` uses two independent
opening model handles loaded from exactly the same frozen checkpoint and
configured full-memo. The postgame model handles are separate and maintain
their own scope and expansion counters. Native mode 4, worlds, depth,
settlement and precision remain identical. Only the opening search budget
is fixed-iteration rather than wall-clock; this prevents timing variation
from changing the opening for the same physical deal. The postgame clock
from `--clock-ms` remains unchanged. No model is mutated during a match,
and the existing native history and search seed streams continue.

The old API and `--opening-iterations 0` retain the P46/P47 search behavior.
The new match API is opt-in. It validates separate schema-5 model handles
and full-memo opening configuration. Python loads the identical checkpoint
for both opening handles; native does not assert equality of arbitrary
model weights. Paired games preserve physical rosters, starter and seed;
only the experimental roles change.

For every physical deal (rosters, starter, seed), the full committed pregame
action trace must be identical across paired swaps, profiles and clocks.
The benchmark rejects an inconsistent trace or incomplete fixed opening.
With deterministic engine RNG this controls the dealt/kept hands without
exposing hidden cards to the agent. We do not change game rules or force a
keep. Record every actual opening action, including forced bottom actions.
For a completed setup with m mulligans, hand size is derived from the rules
as 7-m (or configured opening size minus m), and the complete sequence must
contain m(m+1)/2 bottom decisions and a keep unless the hand is exhausted.

## Reporting

- `opening_audit`: keep, mulligan, bottom counts and starting-hand histograms.
- `opening_clock`, `opening_inference`: fixed-opening work (not a clock test).
- `clock_scope = postgame`: clock, depth, world exposure, and inference
  summaries are postgame-only when fixed opening is enabled.
- `phase_work`: exact observer sums for each phase and experimental role.
- `work`: entire match, maintaining original arena-work reporting.
- `opening_unique_deals`, `opening_trace_checks`: deal coverage and checks.
- Raw per-game records retain both phase samples and depth work.

The original full-memo, physical expansion, and info-set expansion modes
are unchanged. Use P47's original seeds as a paired diagnostic replication,
then fresh seeds for confirmation. A stronger win rate after controlled
opening would support (not prove uniquely) the opening-confound hypothesis.
A fair postgame comparison does not fix bad mulligan decisions in a future
self-playing expansion agent. Fix or retrain that opening separately.
The original runtime limitations (clock overshoots, cache cap, iteration
ceiling, censored games and parallel scheduling) still apply to postgame.

## Validation

Set P48_NATIVE_LIBRARY to the newly built DLL/shared library and run
test_opening_control.py. The tests verify fixed opening parity across
different expansion modes and clocks, exact phase accounting, incorrect
model-handle alias rejection and London mulligan counts. An original P47
run without fixed opening also reports the new actual mulligan counts.
