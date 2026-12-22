# P57 Frontier profiling

The diagnostic build replays four deterministic driver games and borrows selected pre-commit roots. A frozen root is identified by its game configuration, searched-decision ordinal, driver model, seed, rosters and full action-trace digest. Replay checks root metadata and the driver trace. The borrowed position includes the live information history and private knowledge. Each probe uses its own model handle and a fresh search tree. Only the driver chooses game actions.

The reference corpus contains 48 roots from turns 1–23. It includes 29 priority decisions, 9 attacker declarations, 4 blocker declarations, 3 damage decisions and 3 scry decisions. Menus range from 2 to 18 atomic options and battlefields from 1 to 21 permanents. Selection cycles through decision context and turn bands, with menu width and battlefield size used to cover the extremes. This is coverage sampling across four deals. Percentages describe these roots on this CPU and model.

## Reproduction

From the repository root, build a Release DLL with the benchmark probe:

~~~powershell
cmake -S Cards/native -B p57-release -DCARDS_P57_PROFILE=ON -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p57-release --config Release --target cards_priority
./.venv/Scripts/python.exe Cards/benchmark_suite/training_data/benchmark_frontier_profile.py --library p57-release/Release/cards_priority.dll --corpus Cards/artifacts/fitting/p57-frozen-frontier/corpus.json --output Cards/artifacts/fitting/p57-repeat
~~~

Omitting `--corpus` selects the roots again. Each output directory contains the corpus, raw per-root search results, aggregate metrics and run provenance. The driver uses 32 trajectories, four worlds and fixed 128-trajectory Full PUCT openings. Probes use the P56 light-cache Frontier profile, precision 2 and projection reuse 1. This light cache checks the viewer and canonical action prefix under the information identity. The experiment preserves that behavior.

## Reading the counters

The exclusive stage percentages use total instrumented native search time as the denominator. Parent scopes subtract all timed children. Unattributed time includes work outside the scopes and measurement bookkeeping. The known, novel and forced step *inclusive* times answer how long a whole step costs with all of its children. Adding those times to the exclusive percentages would double-count. A known step includes a selected root or internal branching node. Forced single-action steps are counted separately.

`board` measures state and board encoding outside separately timed entity and relation helpers. Some feature construction, such as ability entities and deck relations, runs directly in board encoding. The legal-action bucket includes atomic enumeration and combat proposal enumeration. Additional menu processing and canonicalization appear in the step residuals. The key bucket combines recall digests. Maintenance of those digests happens during observation and is reported under `observe_view`.

Allocation counts and cumulative requested bytes cover ordinary C++ new/new[] in the diagnostic DLL. They exclude aligned allocations, direct C allocation, allocator overhead and memory allocated by other modules. During a step, allocations before node classification are charged to the provisional forced-step bucket. Combine the three step buckets for direct traversal allocations. Tree vector bytes measure reserved node and edge storage at search end. They exclude map storage, menu and inference caches, and world copies. Neither cumulative allocated bytes nor vector capacity is process peak memory.

Fixed-work runs alternate the order of profiling on/off by root and check root visits and all frontier counters for exact parity. The overhead ratio compares the two paths in the same diagnostic binary and includes active timers and allocation counting. Fixed-time throughput is measured with profiling disabled. Per-world loads are saved for fixed-work profiled searches. Root stability is the mean total variation distance of the normalized root visit distributions to the same position at 2,048 trajectories. This measures agreement with a larger search and does not establish playing strength.

## P56 observer investigation

The archived summary stopped in the 100 ms Frontier versus Full PUCT lane. The first missing file was game 33, white/black, seed 4291010006, candidate seat 1. A one-game retry with the archived DLL and settings completed on turn 21 and passed accounting. Decisions from a timed search can vary with scheduling, and the archive contains no trace for the failed game.

The match increments search totals after choosing an action. The decision observer receives an event only after the action is successfully applied. An early exit in between can produce different totals. This is one possible mechanism. The original error did not record the differing counter or the match status, so the historical cause remains unresolved. The benchmark now records game, seat, native status, turn, and each observed/reported counter pair on mismatch, while retaining the check.

## Measurements on the reference corpus

| Budget | New nodes/s | New nodes/search | Known visits/trajectory | Expansions/trajectory | Mean/max macro depth | Mean root policy TV to 2048 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 7,651 | 126.3 | 3.40 | 0.986 | 13.7/61 | 0.169 |
| 512 | 7,623 | 498.0 | 4.72 | 0.973 | 18.2/69 | 0.107 |
| 2048 | 7,627 | 1972.0 | 6.20 | 0.963 | 22.8/105 | 0.000 |
| 25 ms | 8,837 | 223.4 | 4.02 | 0.966 | 15.9/61 | 0.149 |
| 100 ms | 8,581 | 863.6 | 5.27 | 0.929 | 19.7/86 | 0.080 |

At 2,048 trajectories across 48 roots, the timers recorded the following exclusive costs. Allocation counts measure cumulative traffic.

| Stage | Calls | Total ms | ns/call | Search time | Allocations | Requested MiB |
|---|---:|---:|---:|---:|---:|---:|
| forward | 94,704 | 4,201.9 | 44,369 | 31.71% | 229,694 | 75.9 |
| board | 94,704 | 2,654.4 | 28,028 | 20.03% | 12,859,399 | 543.3 |
| observe_view | 1,025,558 | 1,984.6 | 1,935 | 14.98% | 0 | 0.0 |
| policy | 124,099 | 988.4 | 7,965 | 7.46% | 855,263 | 71.8 |
| forced_step | 1,636,330 | 742.3 | 454 | 5.60% | 4,120,586 | 399.8 |
| advance | 2,293,831 | 465.2 | 203 | 3.51% | 1,235 | 0.8 |
| entity | 1,879,959 | 372.2 | 198 | 2.81% | 1,364 | 5.0 |
| action | 353,336 | 345.4 | 977 | 2.61% | 1,261,686 | 38.7 |
| novel_step | 94,656 | 326.3 | 3,448 | 2.46% | 0 | 0.0 |
| known_step | 609,848 | 293.8 | 482 | 2.22% | 0 | 0.0 |
| selection | 609,848 | 208.5 | 342 | 1.57% | 337 | 0.0 |
| legal | 378,867 | 182.3 | 481 | 1.38% | 26,753 | 2.4 |
| relation | 3,369,047 | 79.3 | 24 | 0.60% | 14 | 0.5 |
| expansion | 189,312 | 66.8 | 353 | 0.50% | 324,355 | 40.2 |
| lookup | 704,504 | 63.9 | 91 | 0.48% | 94,887 | 8.8 |
| cache_lookup | 124,099 | 36.4 | 294 | 0.27% | 0 | 0.0 |
| key | 829,601 | 27.5 | 33 | 0.21% | 0 | 0.0 |
| undo | 98,304 | 17.7 | 180 | 0.13% | 0 | 0.0 |
| backup | 98,304 | 7.5 | 76 | 0.06% | 0 | 0.0 |
| world_init | 227 | 4.8 | 20,997 | 0.04% | 454 | 6.5 |
| sampling | 49 | 2.5 | 51,667 | 0.02% | 9,999 | 0.9 |
| image_copy | 227 | 0.8 | 3,557 | 0.01% | 0 | 0.0 |
| determinize | 227 | 0.6 | 2,785 | 0.00% | 0 | 0.0 |
| residual | 0 | 0.0 | 0 | 0.00% | 3,660 | 8.8 |

The remaining 1.35% is outside timed stages. A known branching step averaged 3.35 µs inclusive and a novel branching step averaged 95.54 µs. A forced step averaged 1.18 µs. At 2,048 trajectories the four world ordinals received 25,088, 25,088, 24,064 and 24,064 visits across the corpus. Per-root loads and depth distributions are in searches.json. Mean reserved node/edge vector storage grew from 10.8 KiB at 128 trajectories to 161.3 KiB at 2,048. Active profiling changed fixed-work elapsed time by +3.0%, −0.2% and +6.8% respectively in this pass.

