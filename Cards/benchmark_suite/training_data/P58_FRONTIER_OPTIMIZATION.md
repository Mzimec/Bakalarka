# P58 Frontier search optimizations

P57 identified board encoding and information-view updates as two of the largest costs outside the neural forward pass. P58 changes the work inside those operations while preserving their outputs.

- Board encoding identifies targets of trigger-granting attachments in one scan. The previous loop scanned all cards for each eligible permanent. Canonical card sorting compares scalar keys first and then compares feature rows by reference. Counters and physical slot remain the final tie breakers.
- The information view collects public slots during its address scan and visits only card kinds present in each private hand. It feeds the same ascending catalog order into each player's recall.
- The encoder reuses per-event producer buffers across boards in one inference workspace. Clearing each bucket preserves producer insertion order and retains the capacity for later calls.

The changes apply to the existing native entry points. Search profiles and budget settings are the same as in P57.

## Benchmark protocol

The P57 corpus supplies 48 roots. The original P57 DLL and the P58 DLL use the same model, light information cache, four sampled worlds, precision, and reuse settings. Each configuration runs at 128, 512 and 2,048 trajectories and at 25 and 100 ms. The fixed-work comparison checks the root visit vector, Frontier counters, depth, sampled-world loads and reserved tree vector sizes. Replay also checks the action trace of the four driver games. Fixed-time searches measure new information nodes per native search second with profiling disabled.

Use `benchmark_frontier_profile.py --corpus` for each library and pass the two output directories to `compare_frontier_profiles.py`. The P58 artifacts retain both original-library control passes and the optimized run.

## Results

Throughput is new information nodes per native search second.

| Budget | P57 control before | P58 | P57 control after |
|---|---:|---:|---:|
| 128 trajectories | 8,327 | 8,343 | 8,135 |
| 512 trajectories | 8,184 | 8,034 | 7,805 |
| 2,048 trajectories | 7,876 | 7,612 | 7,442 |
| 25 ms | 8,998 | 8,844 | 8,507 |
| 100 ms | 8,426 | 8,419 | 8,225 |

The optimized run falls within the span of the controls at 512, 2,048 and both time budgets. The observed whole-search difference is comparable to variation between control runs. Across the two baselines, the measured exclusive board stage took 9?14% less time at 2,048 trajectories and information-view updates took 4?8% less time. Forward-pass time varied across runs even though the number of calls was identical.

At 2,048 trajectories the board stage made 9.19 million allocations versus 12.86 million in the control, down 29%. Cumulative requested board-stage bytes dropped from 569.7 MB to 296.2 MB, down 48%. The allocation counters measure cumulative requests and do not capture peak live memory. Workspaces retain producer bucket capacity for their lifetime.

All 288 fixed-work runs (both instrumented and plain) match each control in the fields checked by the comparator. The optimized driver traces also match the frozen corpus. In the 17-test Python run, 16 passed. The external NumPy forward integration test rejected the model schema with both optimized and control DLLs. The historical P56 observer issue remains separately tracked.
