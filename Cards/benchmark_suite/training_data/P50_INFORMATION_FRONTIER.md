# P50: search to the next information node

P49/P49b reuse exact policy/value predictions, but do not change where a
trajectory stops. A trajectory can therefore revisit known nodes and finish at
the depth cutoff without growing the information tree. P50 adds an opt-in
stopping rule: continue through known nodes and forced actions until the first
new branching information node or a terminal state.

## Search behavior

- Profiles `infoset-frontier` and `infoset-cache-frontier` use the actor-view
  information expansion. The corresponding `-root-view` profiles retain the
  separate root-view leaf evaluation when the acting player differs.
- The ordinary depth and settlement limits no longer end these trajectories.
  The first novel node is registered with its outgoing actions, evaluated, and
  backed up along the executed path. No unexecuted child edge receives a backup.
- Forced single-action menus remain simulation steps, not new branching nodes.
- A separate emergency limit defaults to 256 macro actions per trajectory.
  Compound actions can contain additional atomic transitions. The native setter
  accepts 1–1024, or 0 to restore the previous stopping rule.
- Timed searches check the clock every eight macro steps within long
  trajectories, after the initial round covering all admitted worlds. The
  existing checks between trajectories and menu-cache resource guard remain.
  These are cooperative deadlines, not hard real-time guarantees.
- Emergency/deadline cutoffs evaluate the state actually reached. They do not
  substitute a previous information node's value for an executed child state.
- A cache hit reuses the exact evaluated inputs/actions. It is not counted as a
  fresh physical forward. Non-equivalent inputs still require inference.

The existing profiles and application defaults keep their previous behavior.
This changes search allocation, so it is not expected to preserve the actions
selected by the old depth-limited search.

## Accounting

`cards_native_model_information_frontier_stats` exposes searches, trajectories,
expansions, terminals, emergency cutoffs, deadline cutoffs, other cutoffs, macro
steps, information-node visits, and maximum macro steps. Configuration resets
these counters; model configuration must be quiescent as for the other setters.

Every trajectory belongs to exactly one stopping category. Expansions equal
new information nodes; the total tree count additionally includes one root per
search. Terminal trajectories add evidence without adding a node or requiring
a neural leaf prediction. Consequently 1:1:1 is not an invariant.

Primary throughput is **new information nodes / accumulated native search
seconds**, excluding the fixed opening and precreated roots. Repeated node
visits/s is reported separately. Forward counts are actual uncached prediction
requests (with verification requests added), using the existing request-level
accounting; a request can contain multiple action chunks.

## Validation and reproduction

The new integration test checks traversal beyond a deliberately shallow legacy
depth, parity between caps of 256 and 512 when neither binds, exact cached versus
uncached action/report/tree parity, recomputation of cache hits, both value-view
variants, emergency cap 1, a timed search, invalid limits, and legacy reset.
The P45–P49 regressions and five native CTest checks also pass.

Build:

```powershell
cmake -S Cards/native -B p50-information-frontier-build -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p50-information-frontier-build --config Release
ctest --test-dir p50-information-frontier-build -C Release --output-on-failure
```

Pilot:

```powershell
./.venv/Scripts/python.exe Cards/benchmark_suite/training_data/benchmark_information_frontier.py --library p50-information-frontier-build/Release/cards_priority.dll --model Cards/artifacts/fitting/p13b-neural-pregame/pregame-untrained.pv --roster-summary Cards/artifacts/fitting/p48-opening-control/summary.json --output Cards/artifacts/fitting/p50-information-frontier
```

The pilot uses four profiles, 25/100 ms, two matchups, swapped seats, four sampled
worlds, fixed 512-trajectory Full PUCT openings, precision 2 and reuse 1. Each lane
has four games; all 32 games and their opening traces are retained. The model is
the same untrained P13b fixture used in the preceding comparisons. This is a
throughput/behavior pilot, not evidence of strength with a trained model.
Timed algorithms choose different actions and subsequently visit different
positions: aggregate throughput is descriptive, not an identical-state speedup
measurement. Timing quality and unfinished games remain visible in the JSON.
