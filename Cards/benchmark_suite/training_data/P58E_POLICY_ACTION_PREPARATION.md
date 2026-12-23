# P58e Policy and action preparation

The neural proposal path used separately allocated ordered-map nodes for concrete actions, logits and payment multiplicity. P58e stores actions and logits in reusable, sorted search-local buffers. Each proposal includes its enumeration ordinal. Sorting by canonical key and ordinal preserves the first concrete action per key and the original inference row order. The root score buffer is separate from internal menu scratch so sampled-world admission can keep using the original root scores. Prefilter survivor order and combat-plan scoring continue to use the same canonical keys.

Payment multiplicity uses a sorted scratch copy of the canonical base keys. Each key is computed once per retained candidate, and the same count is fed into the original logit adjustment. The neural action encoder also reuses its temporary bound-effect and emitted-link vectors inside the inference workspace. It clears them between actions. Feature row order, checks, model weights, output precision and cache behavior stay the same.

## Validation and timing

Use the P57 corpus of 48 frozen positions, light-cache Frontier and the same model and settings as P58d. The encoder audit compares bit patterns for features, legal action ordering, logits, values and root statistics, and checks selected plans at all three fixed trajectory budgets. The prefilter and Gumbel suites exercise the shared proposal path outside Frontier.

The P58d/P58e matrix uses three paired blocks on separate physical cores with alternating variant order. Each pass covers 128, 512 and 2,048 trajectories and 25, 100, 500 and 1,000 ms. Measure throughput without instrumentation and use the fixed-work instrumented runs to compare allocation traffic. The policy timer starts after the atomic menu is assembled, so some savings from removing proposal maps appear in the traversal stages. The action timer measures native encoding and does not include the associated forward pass.

Reproduce with `run_frontier_matrix.py --p58d P58D.dll --p58e P58E.dll --corpus CORPUS --output DIR`.

## Results

Rates are new information nodes per measured native search second. The paired change column shows the median and range of the three same-core percentage changes.

| Budget | P58d nodes/s | P58e nodes/s | Paired median | Paired range |
|---|---:|---:|---:|---:|
| 128 trajectories | 8,453 | 8,791 | +11.1% | -3.4% to +12.2% |
| 512 trajectories | 8,740 | 8,881 | +8.5% | -3.2% to +14.8% |
| 2,048 trajectories | 8,342 | 8,235 | +6.8% | -4.2% to +7.8% |
| 25 ms | 9,210 | 9,525 | +6.9% | +0.1% to +7.3% |
| 100 ms | 9,000 | 9,002 | +6.6% | -0.7% to +7.8% |
| 500 ms | 8,069 | 8,169 | +7.6% | -4.8% to +8.6% |
| 1,000 ms | 7,608 | 7,804 | +9.8% | -5.0% to +11.4% |

| Stage at 2,048 trajectories | P58d allocations/call | P58e allocations/call | P58d ns/call | P58e ns/call |
|---|---:|---:|---:|---:|
| policy | 6.892 | 2.298 | 7,358.5 | 7,174.4 |
| action | 1.574 | 0.054 | 984.9 | 852.5 |
| forced_step | 1.174 | 0.387 | 356.8 | 374.2 |
| forward | 2.425 | 2.425 | 46,652.6 | 47,442.7 |

All six passes matched all 288 fixed-work rows, counting the instrumented and plain variants. The separate audit matched P58d bit for bit on all 48 frozen roots and 144 selected plans. The native priority fixtures and 31 Python regression tests passed.
