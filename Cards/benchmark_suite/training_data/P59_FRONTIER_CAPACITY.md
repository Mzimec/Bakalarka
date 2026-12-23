# P59 — Frontier capacity and forward-pass localization

Baseline: `14b08994f7c8ae077a68ff264d38ae87ac15788e` (P58e).

## Why

The timed search's "cache limited" diagnostic refers to the **physical action
menu store**, not the information-node inference cache. Its 8 MiB *logical*
charge includes full original menu headers/candidates even for compact forced
passes. The actual compact store can retain significantly less. The old stop
after a completed backup is a deliberate safety boundary, not a deadline.
P59 keeps that boundary and does not evict physical menus or alter canonical
information identity, priors, values, backup, action selection, or training.

Set `CARDS_FRONTIER_MENU_CACHE_MIB` to an integer 1–256 before starting
Frontier. The default is still 8 MiB; non-Frontier searches retain their old
limit. Invalid values reject the Frontier configuration. The charge/accounting
formula is deliberately unchanged across capacities for an isolated experiment.
This is a per-search logical budget, not an RSS ceiling; it multiplies with
parallel workers and excludes tree/index storage, inference caches, worlds,
allocator overhead, and temporary menus. Do not select 256 MiB by default.

The new probe reports logical charge, configured limit, distinct full and
forced-pass entries, refused insertions, and estimated retained bytes based on
actual vector capacities and allocated pass blocks. Retained bytes are not RSS.
The report is collected after the search loop; its nanoseconds are emitted
separately and included in measured native elapsed time. Stop reasons are
cache, trajectory limit, deadline, or successful fixed-work completion. Timed
probes now support up to 5 seconds and have an explicit trajectory ceiling.

## Forward localization

P59 adds nested exclusive/inclusive stage timers for semantic, entity,
entity pooling, regular relation, requirement relation, relation pooling,
global pooling/state, stack context, argument projection/tree, action
projection, value/policy heads, and reusable workspace initialization. These are
P57 probe stages and do not pass a different forward-options mask or turn off
feature/incremental caches. The existing `forward` stage now has exclusive
residual time; compare **inclusive_ns** for total forward time with P58e.
Per-row instrumentation is expensive: use uninstrumented rows for throughput,
fixed-work instrumented rows for relative attribution, and check overhead.
This is not a new inference architecture.

Static semantic bundles and deck embeddings are already precomputed/reused.
Dynamic entity rows depend on the observable entity and public-state facts;
live topology and sparse requirement rows additionally depend on the board
and relation endpoints. Global rows depend on phase, player resources,
knowledge and history. Reusing these rows by card ID alone is unsafe.
The existing board-reuse modes and exact encoder audits remain available;
run those in a separate experiment, not simultaneously with the capacity
sweep. P59 introduces no new cross-state feature reuse.

## Build and validate (PowerShell)

From repository root, keep the P58e build intact.

```powershell
cmake -S Cards/native -B p59-build -DCARDS_P57_PROFILE=ON -DCARDS_INFERENCE_AVX2=ON
cmake --build p59-build --config Release --parallel
ctest --test-dir p59-build -C Release --output-on-failure
$Suite = "Cards/benchmark_suite/training_data"
python -m unittest discover -s $Suite -p test_frontier_capacity.py
```

Use the same CMake precision/reuse flags as the P58e build. The probe itself
configures precision/reuse via the existing benchmark. Set the corpus to the
same P57 frozen input and use the same model/roster files; optional
`--model` and `--roster-summary` overrides are passed through to the probe.

### Short capacity screen

```powershell
$Dll = "p59-build/Release/cards_priority.dll"
$Corpus = "PATH_TO_EXISTING_P57/corpus.json"
python "$Suite/run_frontier_capacity.py" --library $Dll --corpus $Corpus --output Cards/artifacts/p59-capacity-screen --capacities 8 32 64 --max-roots 6 --repeats 1 --clock-ms 500 1000 2000 5000
```

This runs one variant at a time; six frozen roots instead of 48 keep the first
screen manageable. Inspect `comparison.json` and individual `summary.json`.
If 64 MiB still saturates, test 128 MiB with the same roots, not all workers at
once. A trajectory-limit stop at 65,536 trajectories is distinct from a
cache stop. A search can overshoot the deadline cooperatively. Report both
new nodes/search and nodes/s, stop reason fractions, and retained memory.
Do not interpret the absence of a *cache* stop as proof the full wall-time
budget was used if the trajectory ceiling was reached.

### Confirm the chosen capacity

For example, if the screen selects 64 MiB, use:

```powershell
python "$Suite/run_frontier_capacity.py" --library $Dll --corpus $Corpus --output Cards/artifacts/p59-capacity-confirm --capacities 8 64 --max-roots 48 --repeats 7 --clock-ms 25 100 500 1000
```

The runner alternates AB/BA across seven serial same-library paired blocks,
warms each root with 128 unrecorded trajectories, and optionally pins every
subprocess to the same Windows `--cpu-mask`. It validates fixed-work visits,
frontier counts, depth and tree sizes against the first run. The summary
includes paired median, P10/P90 and min/max. Keep other machine workload
constant; the seven pairs are an engineering estimate, not a significance test.
Run the 2s/5s cases on the winning capacity separately if desired.

To inspect the forward breakdown on the full corpus without long clock runs:

```powershell
python "$Suite/benchmark_frontier_profile.py" --library $Dll --corpus $Corpus --output Cards/artifacts/p59-forward --menu-cache-mib 64 --iterations 128 512 2048 --clock-ms 25 100 --warmup 128
```

Check the fixed-work parity and report `nn_*` stages ranked by exclusive
percentage of elapsed profiled search time, with calls and ns/expansion.
Use inclusive forward time when comparing to the earlier P58 report.

## Acceptance

- Fixed searches match at every tested capacity that fits the full run.
- A small cap deliberately triggers the timed cache stop; larger caps allow
  additional completed trajectories without changing fixed-work statistics.
- Select the lowest capacity with no cache-limited searches at the intended
  production budget and acceptable measured memory per concurrent worker.
- No new approximate reuse or model semantics change.

This patch does not claim that 64 MiB will suffice for 5s on every root or
change production defaults before the measurements.
