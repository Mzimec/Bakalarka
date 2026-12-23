# P58b Allocation-Free Board Encoding

P58b removes nearly all ordinary C++ allocation requests from steady-state board encoding on the frozen Frontier corpus. It uses the original feature schema and search settings.

- Each tactical check stores up to four child indices inline and retains a vector fallback for larger requirements and compound actions. Payment checks use a two-bit set per ordinary reference to track taps and sacrifices. References outside the card/player range retain an exact fallback.
- The per-card requirement assessment cache uses a reusable vector and per-slot heads. This replaces a temporary hash table. Factorized links use a reusable vector sorted by the original requirement key, counterpart and availability. The first status for each counterpart is its old minimum, and rows are emitted in the old ordered-map order.
- Printed ability membership and semantic bundles already come from generated static tables. The encoder writes ability entities and links directly into row buffers. Deck structure is created once per roster. When dynamic deck embeddings are enabled, inference already reuses them per model and immutable deck profile. P58b leaves these mechanisms in place.
- Scratch lives in the inference workspace. Each board clears its logical contents, and independent searches and model handles do not share the scratch. Resource-dependent checks still run on the current state.

## Frozen-position benchmark

Order was P57, P58, P58b, P58b, P58, P57. Each pass replays all 48 original positions with the same model, cache mode, world seeds and budgets. The table uses the median of two aggregate rates per version. Fixed-work rows run exactly the same number of trajectories, and timed rows use the same deadline. Throughput uses uninstrumented searches.

| Budget | P57 nodes/s | P58 nodes/s | P58b nodes/s | P58b vs P58 | P58b search latency p10 / p50 / p90 |
|---|---:|---:|---:|---:|---:|
| 128 trajectories | 7,057 | 7,730 | 8,622 | +11.5% | 9.9 / 15.0 / 19.7 ms |
| 512 trajectories | 6,870 | 7,519 | 8,317 | +10.6% | 42.1 / 59.8 / 75.7 ms |
| 2,048 trajectories | 6,558 | 7,169 | 7,685 | +7.2% | 189.7 / 257.0 / 304.1 ms |
| 25 ms | 7,749 | 8,431 | 9,160 | +8.6% | 25.2 / 25.3 / 25.6 ms |
| 100 ms | 7,188 | 7,993 | 8,564 | +7.1% | 100.7 / 101.0 / 101.5 ms |

Per-root latency percentiles summarize the medians of both runs for each root. The JSON comparison also carries both individual rates and per-root node throughput.

| Stage at 2,048 trajectories | P57 | P58 | P58b |
|---|---:|---:|---:|
| Board allocations / call | 135.79 | 96.99 | 0.10 |
| Board bytes / call | 6,015.08 | 3,127.64 | 341.90 |
| Board exclusive (microseconds) | 31.14 | 26.28 | 19.73 |
| Board inclusive (microseconds) | 36.42 | 31.60 | 24.74 |
| Forward (microseconds) | 50.27 | 46.30 | 44.55 |
| Known step inclusive (microseconds) | 3.98 | 3.60 | 3.47 |
| Novel step inclusive (microseconds) | 107.12 | 98.33 | 87.82 |
| Forced step inclusive (microseconds) | 1.40 | 1.29 | 1.25 |
| Tree lookup (ns) | 142.09 | 118.22 | 124.18 |
| PUCT selection (ns) | 520.66 | 474.49 | 456.53 |
| Node expansion (ns) | 570.42 | 558.16 | 526.15 |
| Cache lookup (ns) | 499.63 | 447.61 | 438.84 |
| Forced step exclusive (ns) | 565.97 | 544.61 | 529.80 |

P58b median instrumentation overhead was +8.1%, +6.7% and +3.4% at fixed work. The P57-to-P58 increases in lookup, selection, expansion, cache lookup and exclusive forced-step time did not reproduce in this run. The two P57 controls vary materially even in forward latency and absolute throughput. These data do not isolate clock variation, machine load, cache effects or active profiler cost as the cause. None of those traversal stages changed in P58b.
## Reproduction and correctness checks

Build the diagnostic DLL with the P57 settings (`CARDS_P57_PROFILE=ON`, AVX2, precision 2 and projection reuse 1). Keep allocation attribution disabled during the timed comparison. For each DLL run `benchmark_frontier_profile.py --library DLL --corpus Cards/artifacts/fitting/p57-frozen-frontier/corpus.json --output DIR`. Name the two repetitions `p57-0`, `p57-1`, `p58-0`, `p58-1`, `p58b-0`, `p58b-1`, then run `summarize_frontier_ab.py DIR --output COMPARISON.json`.

Run the same replay with `--audit-only` on P58 and P58b to capture exported feature-row bytes, legal actions, native logits and value. Add `--audit-reference OLD/encoder-audit.json` to enforce parity by root. The audit also compares fixed-work selected macro-action sequences, root action statistics, value and search work at all three trajectory counts. Each of the 48 feature and prediction audits and all 144 action-plan audits matched exactly. No floating-point differences were observed. Across all six timing runs, the fixed-work comparator checked visits, expansion and cutoff counts, trajectory depths, world loads and reserved tree vector sizes. Driver action traces also matched the frozen corpus.

For separate allocation attribution, rebuild with `CARDS_P58B_ALLOCATION_DIAGNOSTICS=ON` and add `--board-allocations`. This extra attribution build is excluded from all timing comparisons. Allocation counts include ordinary C++ allocation requests and exclude C allocation, allocator overhead, and aligned allocations. Requested bytes are cumulative traffic; vector capacity can persist for a workspace's lifetime.

## Remaining allocation traffic

The separate allocation pass measured 94,704 board encodings at the largest fixed budget. These tags attribute requests at the innermost matching helper, including any row-vector growth within it.

| Source | Allocation calls | Requested bytes |
|---|---:|---:|
| ability_rows | 4,598 | 19,888,179 |
| deck_rows | 0 | 0 |
| live_topology | 2,871 | 8,002,707 |
| requirement_assessment | 453 | 1,288,575 |
| bound_requirements | 976 | 2,470,043 |
| other_board_work | 707 | 729,659 |

Ability rows account for the largest remaining share because those helpers append to the shared entity and relation buffers. There is no separate per-ability container. Live topology covers producer and link buffers and emitted relation rows. Requirement assessment includes growth of the check vector and the inline-child overflow path. Bound requirements covers assessment/binding scratch and emission of requirement rows. Deck-row generation recorded no ordinary allocations inside board encoding in this workload. This does not measure construction of cached deck profiles outside the board stage.

The final diagnostic build matched the P58 encoder audit and passed 15 selected native-backed Python regression tests covering feature reuse, search accounting, timed search, expansion, fixed openings, inference cache and Frontier.
