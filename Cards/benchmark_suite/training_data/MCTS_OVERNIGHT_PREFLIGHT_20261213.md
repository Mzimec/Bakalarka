# Overnight G3–G6 preflight

The [PowerShell command for G3–G6](MCTS_GENERATION_COMMANDS.md#overnight-generation-3-through-generation-6)
uses the promoted G2 checkpoint and imports the verified G1 and G2 lossless
dictionaries as replay. All new measurements were written under
`Cards/artifacts/fitting/20261213-overnight-preflight`.

## Complete fitting epoch

Both runs used preconverted G2 training and validation shards, G1 training
replay, the promoted G2 weights and Adam state, combined kernels, batch size
64, four mixed shards and seed 71. Each processed 66,246 training positions
in 1,134 updates and evaluated 6,161 validation positions before and after
training. Both runs recorded the same training batch-order hash. The
end-to-end interval includes startup, the initial validation pass,
checkpoint serialization, native export and export parity checks.

| BLAS threads | Epoch wall s | End-to-end wall s | Fit CPU s | Training positions/s in epoch | Peak process RAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 230.79 | 243.78 | 237.23 | 287.0 | 511.5 MiB |
| 8 | 204.46 | 217.35 | 483.53 | 324.0 | 531.1 MiB |

Eight threads cut end-to-end wall time by **11%** and used about **2×** the
CPU time. The overnight command uses eight threads for fitting only and
keeps collection and arena processes at one BLAS thread each. The two
thread counts produced slightly different final validation results
(policy cross-entropy 1.04010 and 1.03872, value MSE 0.54071 and 0.53957).
Resume fitting with the original thread setting.

| Stage | 1 thread wall / CPU s | 8 threads wall / CPU s |
| --- | ---: | ---: |
| Profiled setup | 0.40 / 0.38 | 0.41 / 0.41 |
| Validation before epoch | 9.77 / 9.52 | 9.66 / 15.64 |
| Load and validate 200 training shards | 2.69 / 2.64 | 3.56 / 3.11 |
| Pack training batches | 24.14 / 23.63 | 24.48 / 24.08 |
| Training forward, including semantic packing | 84.74 / 83.19 | 79.93 / 175.61 |
| Training loss and backward after forward | 104.93 / 103.19 | 81.60 / 242.52 |
| Optimizer update | 1.81 / 1.73 | 1.80 / 1.69 |
| Validation after epoch | 9.27 / 9.09 | 9.81 / 16.64 |
| Serialize and write selected checkpoint | 0.04 / 0.03 | 0.03 / 0.03 |
| Export and native parity checks | 0.78 / 0.66 | 0.73 / 0.84 |

The table splits training forward, backward and the optimizer into
non-overlapping timings. Shard loading includes NPZ decoding (2.29 s and
3.13 s wall, respectively). About 3.2 s of each epoch is loop and profiling
overhead outside these stages. Process startup and the initial manifest
scan are included in end-to-end wall time. The raw profiles contain the
substage durations for both validation passes and for native export.

## Matched BLAS batches

Each setting ran in a fresh process with the same G2 input rows, promoted model
and optimizer state. The sample covered early, middle and late positions
from six G2 training shards. Four updates per phase processed 656 positions
at a batch size of up to 64. One warm-up update, initial shard decoding and
checkpoint loading were outside the interval. All four settings produced
the same batch-order hash. CPU is process time summed across its threads.

| BLAS threads | Packing wall s | Packing and updates wall s | CPU s | Positions/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.251 | 1.856 | 1.813 | 353.4 |
| 2 | 0.255 | 1.742 | 2.172 | 376.7 |
| 4 | 0.255 | 1.694 | 2.766 | 387.1 |
| 8 | 0.265 | 1.675 | 4.109 | 391.5 |

## Matched collection

Each lane used the same G2 teacher, seed `174000000`, four worlds, a
256-trajectory ceiling, depth 12, menu caching, request tiers on both splits
and the 50-turn / 8,000-decision caps. Each archived 40 training and 40
validation games across the ten matchups. The interval includes process
startup, game simulation, shard serialization and the collection report.
All three runs matched on the 80 attempts, 472,488 trajectories and 5,252
searches.

| Workers | Wall s | Games/s |
| ---: | ---: | ---: |
| 8 | 47.37 | 1.689 |
| 12 | 42.67 | 1.875 |
| 16 | 42.25 | 1.893 |

Sixteen workers had the highest measured throughput. The margin over 12 was
about 1% in this single sample. The benchmark used two-game shards to expose
40 independent jobs in a short run. The overnight run retains ten-game shards.

## Interruption verification

Collection stopped after three committed shards and resumed to all 80 games.
The three existing shards had identical SHA-256 hashes after resumption.

A separate fit on those games was terminated after its epoch 1 journal was
written. The epoch checkpoint and fitting profile were already on disk.
Restarting the same fit continued at epoch 2. This was verified with both one
and eight BLAS threads, each compared with an uninterrupted control using
the same thread count. Every saved tensor and optimizer array was exactly
equal. The batch order, validation metrics, early stopping decision and
exported native model also matched. Each resumed profile contained both
epochs once.

The learning runner retains completed shards and the latest committed fit
epoch across restarts. A fit interrupted during an epoch repeats that epoch.
An incomplete arena is started again while a published arena summary is
reused. The per-generation console log appends after any restart.

## Reproduce the benchmarks

Run the commands below from the repository root. Set `$out` to a new
benchmark directory. Each sweep writes its own output files.

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$archive = 'Cards/artifacts/worktrees/fitting-optimization/Cards/artifacts/fitting/20261213-epochs'
$state = Get-Content 'Cards/artifacts/stack-context-build/contextual-schema5-g2-g5/state.json' -Raw | ConvertFrom-Json
$g2 = $state.generations[0].candidate
$library = $state.options.library
$out = 'Cards/artifacts/fitting/overnight-preflight-repeat'

foreach ($threads in 1, 2, 4, 8) {
    & $python -B "$suite/benchmark_overnight.py" fitting-lane --library $library `
        --checkpoint $g2.weights --data "$archive/g2-dictionary" --threads $threads --seed 71 `
        --output "$out/blas-$threads.json"
    if ($LASTEXITCODE) { throw "BLAS benchmark failed for $threads threads" }
}

foreach ($threads in 1, 8) {
    & $python -B "$suite/benchmark_fitting.py" sweep --sweep single --library $library `
        --checkpoint $g2.weights --data "$archive/g2-dictionary" --replay-data "$archive/g1-dictionary" `
        --threads $threads --epochs 1 --fit-kernels combined --mix-shards 4 --seed 71 `
        --output "$out/epoch-$threads"
    if ($LASTEXITCODE) { throw "Full-epoch benchmark failed for $threads threads" }
}

& $python -B "$suite/benchmark_overnight.py" collection --library $library --model $g2.model `
    --seed 174000000 --output "$out/collection"
if ($LASTEXITCODE) { throw 'Collection benchmark failed' }

& $python -B "$suite/benchmark_overnight.py" verify-resume --library $library --model $g2.model `
    --checkpoint $g2.weights --seed 174000000 --threads 8 --output "$out/resume"
if ($LASTEXITCODE) { throw 'Resume verification failed' }
```
