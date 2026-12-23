# P58d Forced-pass traversal

When Frontier discovers a sampled position whose sole legal action is pass, that action needs neither inference nor a proposal map. The original implementation built an atomic-action map, a logit map and a multiplicity map, then normalized the sole action to a prior of one. It allocated a candidate vector and child-link vector when admitting that menu to the physical cache. P58d uses the same canonical action, score and prior directly, then stores the candidate and child link in one search-local block entry.

The compact path is restricted to Frontier, a sole pass with no continuation, and a non-declaration request. Other menus use the existing proposal and cache paths. Cached passes still verify the exact sampled position key and retain the same deferred observation behavior. Block addresses remain stable when their owning directory grows, which keeps previously borrowed child links valid. The cache uses the original logical byte charge for admission, including at the existing timed-search resource limit. No neural or information-set policy change is intended.

The diagnostic environment switch `CARDS_FRONTIER_FULL_MENUS=1` selects the original Frontier path for comparison. The normal release path uses compact passes for Frontier.

## Validation and timing

Use the P57 frozen corpus of 48 positions, light-cache Frontier and the same model and settings as P58c. Run the existing encoder and plan audit against `p58c/audit-final/encoder-audit.json`. The timing matrix compares P58c and P58d at 128, 512 and 2,048 trajectories and 25, 100, 500 and 1,000 ms. It uses three same-core pairs with alternating variant order on three separate physical cores. The final change column uses within-core paired rates. Profiled fixed-work searches also compare root visits, path depth, expansion counts and world loads, and record allocations attributed to the traversal steps.

Reproduce with `run_frontier_matrix.py --p58c P58C.dll --p58d P58D.dll --corpus CORPUS --output DIR`. Benchmarked throughput runs with timing and allocation attribution disabled. The forced-step allocation bucket also includes some allocations from before a position is classified as branching, so its counts are attributed traversal traffic rather than a count of the forced-pass cache alone.

## Results

Rates measure new information nodes per measured native search second. The paired change is the median of the three percentage changes on the same core.

| Budget | P58c nodes/s | P58d nodes/s | Paired change |
|---|---:|---:|---:|
| 128 trajectories | 8,355 | 9,105 | +9.0% |
| 512 trajectories | 8,254 | 9,108 | +10.3% |
| 2,048 trajectories | 7,969 | 8,668 | +8.8% |
| 25 ms | 8,805 | 9,821 | +11.5% |
| 100 ms | 8,441 | 9,360 | +10.9% |
| 500 ms | 7,705 | 8,449 | +9.7% |
| 1,000 ms | 7,516 | 8,013 | +6.6% |

| Profiled forced-step bucket at 2,048 trajectories | P58c | P58d |
|---|---:|---:|
| Allocations per step | 2.518 | 1.174 |
| Requested bytes per step | 256.225 | 141.958 |
| Exclusive ns per step | 531.232 | 344.975 |
| Inclusive ns per step | 1,172.388 | 953.695 |

All six runs matched all 288 fixed-work rows, counting the instrumented and plain variants. The separate audit matched P58c bit for bit on all 48 frozen roots and 144 selected plans. The native priority fixtures and 15 native-backed regression tests passed.

The forced-step bucket requested 53.4% fewer allocations and 44.6% fewer bytes at 2,048 trajectories. Inclusive forced-step time fell 18.7%. The throughput gain appeared in two of the three blocks at all budgets. The third block was mostly slower, so the magnitude remains sensitive to timing conditions. The 1,000 ms cache guard stopped 41.7% of P58c roots and 45.8% of P58d roots in the median run. The guard charges the same logical cost in both variants, but faster traversal can reach it sooner.
