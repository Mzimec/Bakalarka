# Schema 5 fitting profile and optimized NumPy kernels

The original measurements came from the `fitting-optimization` worktree.
The fitting tools now live in the main checkout. The commands below read
the archived inputs and write new profiles, weights and exports under
`Cards/artifacts/fitting`.

## What the archive already shows

Generation 1's archived fit took **7,778.5 s wall / 7,745.7 s CPU** across
eight epochs, including validation and export. Each epoch processed 36,356
training positions. That gives about **37.4 training positions/s** over
the whole fit. The archive has total timing and no stage breakdown.

Archive headers report the sizes below. The decoded columns include the
uncompressed NumPy entries and their small file headers.

| Dataset | Split | Shards | Compressed | Decoded | Median / largest decoded shard |
|---|---|---:|---:|---:|---:|
| Generation 1 | Train | 100 | 145 MiB | 15.19 GiB | 148 / 263 MiB |
| Generation 1 | Validation | 10 | 7 MiB | 0.71 GiB | 64 / 119 MiB |
| Generation 2 | Train | 100 | 86 MiB | 9.20 GiB | 87 / 192 MiB |
| Generation 2 | Validation | 20 | 18 MiB | 1.89 GiB | 100 / 164 MiB |

Generation 2 plus Generation 1 replay expands to about **24.4 GiB** of
training data. The current scheduler uses each training shard once per
epoch, in shuffled groups. A modest decoded cache can therefore have
limited reuse, especially for training shards. Measure decode and
reconstruction cost separately before deciding whether to cache shards,
reuse packed features, or focus on the NumPy kernels.

## Short profile on the archived shards

The December 13 run read all archive headers, decoded two shards per split
and generation, and profiled 47 Generation 2 positions from three
matchups. It used the Generation 1 checkpoint and one BLAS thread. The
three batches contained 16, 16, and 15 early, middle, and late positions.
Each batch was measured over three updates. Generation 2 was fitting
concurrently, so these numbers diagnose where time goes. An isolated
full epoch is needed to compare speed or convergence.

### Why decompression expands the dataset

| Training array | G1 decoded | G2 decoded | G1 nonzero density | G2 nonzero density |
|---|---:|---:|---:|---:|
| Relations, 305 float32 columns | 10.96 GiB | 6.49 GiB | 2.32% | 2.03% |
| Entities, 139 float32 columns | 2.44 GiB | 1.63 GiB | 3.24% | 2.87% |
| Arguments, 296 float32 columns | 1.63 GiB | 0.97 GiB | 2.26% | 2.12% |

These three members account for **98.9% of decoded training bytes** in
both generations. File-to-decoded expansion was **107.6×** for G1 and
**109.8×** for G2. Most entries are zero and many complete rows repeat.
In two G2 shards, samples of 4,096 relation rows contained only 81 and
222 distinct rows. Deflate compresses those patterns efficiently. The
dataset already uses offsets for ragged row counts. The sampled shards
had zero stored padding rows. Padding every position in a shard to its
maximum count would add 89–411 MiB in the two G2 training shards inspected.

- **Sparse features.** With float32 values, uint16 column IDs, and uint32
  row offsets, estimated CSR storage for the three dominant matrices is
  **3.95%** of their dense payload on the G1 sample and **3.56%** on G2.
  Space for local graph endpoints remains separate. These are storage
  estimates. The benefit in fitting depends on gathering sparse rows into
  the current batch or operating directly on the sparse representation.
- **Packed graph and row dictionaries.** Local owner IDs, endpoints and
  offsets already occupy only about 226 MiB across the two training
  datasets. Packing those integers saves comparatively little. Test exact
  dictionaries for the repeated relation and argument **feature rows**
  against CSR. Keep local IDs, edge order and argument parent links.
- **Narrower types.** In sampled shards the relation endpoint columns fit
  uint8 and the argument indices fit int16. Check the maximum range and
  negative sentinels in each shard before using a narrower integer type.
  A float16 round trip changed every nonzero value in the sampled entities,
  relations and arguments. Keep float32 values for a lossless change.
- **Shared semantics.** Shards already store native bundle IDs. Expansion
  happens inside the NumPy batch. The three batches expanded
  **23,261–33,158 semantic rows** but contained only **317–392 distinct
  rows** per batch. The expanded float64 matrix alone was 60–85 MiB per
  batch. Reuse semantic projections within each forward pass and sum the
  gradient contributions for repeated rows. Cache the static table across
  updates and recompute its learned embeddings after weight changes.

### Fitting cost and memory

| Sample | Feature packing, positions/s | Forward after packing, positions/s | Loss and backward, positions/s | Complete update, positions/s |
|---|---:|---:|---:|---:|
| Early | 87 | 241 | 197 | 48 |
| Middle | 61 | 190 | 162 | 36 |
| Late, relation-heavy selection | 126 | 166 | 128 | 46 |

Stage rates use their own elapsed time. Across the three batches, feature
packing took **51.0%** of update wall time, forward math **21.7%**, loss and
backpropagation **26.8%**, and clipping plus optimizer updates **0.6%**.
The instrumented forward calls matched the original logits and values
exactly on each batch.

Dataset decoding ran at **321–457 MiB/s** of decoded arrays. In the batch
probe, decoding peaked at **345 MiB** resident, building examples peaked at
**390 MiB**, and the packed forward pass peaked at **460 MiB**. These are
sampled process working-set peaks, including memory already resident.
Sampling can miss a short-lived allocation. Per-phase start, end, and
sampled peak are in the report.

The probe measured about **23.6 ms per training position** for updates and
**2.8 ms** for object reconstruction. Amortizing decode and shard validation
over every saved position in the measured shards adds about **0.75 ms** per
position. This gives a short-sample estimate of **44%** for feature packing,
**19%** for forward math, **23%** for loss and backward, **10%** for object
reconstruction and **3%** for loading and shard validation. It excludes
held-out validation, I/O for checkpoints and epoch scheduling.

1. Reuse identical semantic rows and pack immutable features directly from
   arrays. This addresses the largest measured cost and can also reduce the
   forward and backward work.
2. Prototype lossless sparse or dictionary-coded rows, materialized only for
   the active batch. Measure peak memory and decode cost separately before
   deciding whether to keep a cache.
3. Profile forward and backward again after packing improves. Compare update
   gradients, optimizer moments, checkpoint bytes on the unchanged path and
   native export predictions. Consider a backend change once those costs are
   isolated.

## Packed NumPy kernels and lossless storage

Fitting now has four opt-in comparison modes. `reference` is the default.
`semantic` packs the original Python feature objects with shared semantic
rows. `arrays` gathers batch rows directly from the shard offsets and runs
the packed projections with semantic expansion. `combined` gathers from
the shard and projects each distinct semantic row once. The packed modes
also compute the normalized state and contextual action projections once.

The semantic table stores raw float64 inputs and bundle-to-row indices.
For each batch, a multiplicity matrix maps projected rows into bundle sums.
Its transpose aggregates semantic gradients before the semantic layer's
backward pass. Every forward pass computes learned embeddings from the
current weights. The shard path rebases local endpoints and argument
parents to the batch while preserving action order, supervision masks and
the existing replay sampler.

### Matched short comparison

The test reused 47 archived G2 positions across the three stage buckets
with one BLAS thread, the G1 checkpoint and three updates per batch.
Time includes construction of each batch from already decoded shards.
Model loading, shard loading and held-out validation are measured
separately. Each mode ran in its own process for the memory comparison.

| Kernels | Speedup on the short batches | Peak process RSS |
|---|---:|---:|
| Reference | 1.00× | 712 MiB |
| Semantic | 2.86× | 527 MiB |
| Arrays | 1.96× | 663 MiB |
| Combined | **8.31×** | **473 MiB** |

The combined kernels projected 317–392 semantic rows per batch. The
reference projected 23,261–33,158. The maximum absolute difference in
predictions, gradients, weights or Adam state was **8.9e-15** at the
comparison cutoffs. The test gates comparisons at relative tolerance
`2e-8` and absolute tolerance `2e-10`. A separate smoke fit used the
normal learner and verified native export parity. Its dense and
sparse-dictionary inputs produced byte-identical checkpoints and exports.
The benchmark suite includes exact float32 round trips for each codec
and a graph with interleaved argument owners. **42 Python tests passed.**

### Storage comparison on two G2 training shards

The converter stores float32 bits exactly, including signed zeros.
Graph endpoints, owner indices, action offsets and argument parents stay
in the existing arrays. The fit reads the selected feature slices when it
builds the batch. Conversion preserves the original dataset manifest so
replay can identify the same games.

| Storage | Decoded payload per shard | Load and validate | Pack a 16-position batch |
|---|---:|---:|---:|
| Original dense | 63.9–97.0 MiB | 207–284 ms | 3.5–4.2 ms |
| CSR | 2.85–4.49 MiB | 27–29 ms | 6.3–8.6 ms |
| Row dictionary | 1.35–2.01 MiB | 21–22 ms | 3.9–5.3 ms |
| Sparse row dictionary | 0.87–1.23 MiB | 20–21 ms | 6.9–10.0 ms |

The row dictionary is the first storage candidate for an isolated epoch
comparison. It reduced decoded payload by about **98%** in both samples.
The sparse dictionary saved about another 0.5–0.8 MiB per shard with more
slice-expansion work. Factorizing the static relation and argument
projection could reduce more work by projecting each dictionary row with
the static weight slice, then adding the endpoint and semantic products
before the activation. Recompute the static product each update and
accumulate its gradients by row ID. The current kernels materialize the
selected rows and use the original dense matrix products.

The short comparisons ran while Generation 2 was fitting. The full-archive
matched timing matrix, BLAS and batch-size sweeps, and playing-strength
evaluation remain open. The short speedup covers batch construction and
updates only.

## Complete dictionary archives and three-epoch smoke comparison

The converter processed **230 shards**, including G2 training and validation
and the G1 replay archive. Every converted feature row was compared against
the original float32 bits. Dataset manifests are byte-identical.

| Archive | Shards | Original decoded payload | Dictionary decoded payload | Dictionary files |
|---|---:|---:|---:|---:|
| G1 training | 100 | 15,554 MiB | 293.4 MiB | 15.5 MiB |
| G1 validation | 10 | 727 MiB | 16.3 MiB | 0.84 MiB |
| G2 training | 100 | 9,423 MiB | 199.2 MiB | 10.0 MiB |
| G2 validation | 20 | 1,939 MiB | 40.6 MiB | 2.05 MiB |

G2 training plus G1 replay went from **24.4 GiB to 492.6 MiB**, about
**51× smaller** decoded. Full conversion and verification took **77 s**
for G2 and **134 s** for G1 in a below-normal-priority process. This
one-time cost is separate from fitting.

The smoke matrix ran three complete epochs on **64 training positions**
from one G2 game and one replay game, plus **35 validation positions**
from one G2 game. All lanes restored the same G1 checkpoint and optimizer.
Each epoch used identical batch-order hashes and update counts.

| Lane | Fit wall time | Process wall time |
|---|---:|---:|
| Dense reference | 12.50 s | 14.76 s |
| Dense combined | 3.57 s | 5.96 s |
| Dictionary reference | 9.88 s | 12.30 s |
| Dictionary combined | 2.37 s | 4.04 s |
| Dictionary combined, 32 MiB cache | 2.42 s | 4.05 s |

Fit time includes validation, checkpoint serialization, native export and
the export parity check. Validation loss followed the same trajectory in
every lane, **2.012824 → 1.993941 → 2.004352 → 1.999187**, and selected epoch
1. The maximum absolute validation difference was **2.2e-16**, and the
maximum saved weight or Adam-state difference was **4.1e-16**. The first
fit reached the reference validation loss at about 5.0 s in the control
and 0.88 s with dictionary storage and combined kernels. This validates
the end-to-end path on a small sample. It has only one validation game.

The 32 MiB cache retained 1.61 MiB of encoded shards with seven hits and
three misses during the measured epochs. It made no clear difference to
total wall time at this size. The payload budget covers the cache, with
working memory for active batches measured separately. An isolated
comparison at 256 and 640 MiB can show how many complete-archive reads
it avoids. The G2 validation and G1 replay training payloads together
with G2 training total about **533 MiB** before batch allocations.

### Static projection probe

With static row IDs already available, the factored relation affine
product was **2.33–2.37×** faster, and its weight-gradient product was
**1.43–1.66×** faster on the three measured batches. The relation batches
had **117–200** distinct static rows out of **1,876–3,360** rows.
Discovering row IDs from dense arrays cost **14–23 ms per batch**.
Entity weight gradients were slower with the factorization. The next
candidate is to carry the already stored relation row IDs into the fit
and keep dynamic endpoint products intact. The probe did not change
training projections.

## Main checkout verification

After Generation 2 finished, the combined kernels in the main checkout
completed one full fit epoch with the verified dictionary archives and
the original Generation 1 warm-start checkpoint. The fit processed
**66,246 training positions** in **1,134 updates** and evaluated **6,161
validation positions**. It took **204.9 s** including initial validation,
the epoch, checkpoint writing, native export, and the export parity
check. Peak process RSS was **507 MiB** with one BLAS thread and batch
size 64. The report is under
`Cards/artifacts/fitting/20261213-main-verified`.

The archived Generation 2 reference and the optimized fit both recorded
**64.52%** policy top-1 accuracy after epoch one. Policy cross-entropy differed by **9.6e-8**
and value MSE by **2.03e-7**. The baseline was historical. Use the matched
matrix below to measure a full-epoch speedup and compare convergence.

## Commands

Run from the main repository root. The verified replay archives and
historical measurements are still in the fitting worktree.

```powershell
$main = (Get-Location).Path
$python = "$main/.venv/Scripts/python.exe"
$recorded = "$main/Cards/artifacts/worktrees/fitting-optimization/Cards/artifacts/fitting"
$verified = "$recorded/20261213-epochs"
$out = "Cards/artifacts/fitting"
$artifacts = "$main/Cards/artifacts/stack-context-build"
$pilot = Get-Content "$artifacts/full-game-pilot/state.json" -Raw | ConvertFrom-Json
$library = $pilot.options.library
$g1 = $pilot.generations[0]
$g2Data = "$artifacts/contextual-schema5-g2-g5/generation-001/data"
$env:CARDS_PYTHON_REFERENCE = "$main/Cards/artifacts/worktrees/cpp-mcts/Cards"
$suite = "Cards/benchmark_suite/training_data/benchmark_fitting.py"

& $python -B $suite shard-sizes --data $g1.dataset --data $g2Data
```

### Reproduce the short diagnostic

```powershell
$short = "Cards/artifacts/fitting/short-repeat"
& $python -B $suite dataset-profile --library $library --data $g1.dataset --shards-per-split 2 --output "$short/g1.json"
& $python -B $suite dataset-profile --library $library --data $g2Data --shards-per-split 2 --output "$short/g2.json"
& $python -B $suite probe --library $library --data $g2Data --checkpoint $g1.candidate.weights `
    --threads 1 --scan-shards 3 --batch-size 16 --repeats 3 --output "$short/probe-memory.json"
```

The first reports are archived under `$recorded/20261213-short`.
The dataset report lists compressed and decoded bytes
for every NPZ member across the split. Shapes, dtypes, density, padding and
representation estimates come from the selected shards. Increase
`--shards-per-split` for broader coverage. The probe records coarse phase
timings first and collects line timings in separate updates.

### Compare the optimized kernels and storage

```powershell
$inputs = @("--library", $library, "--data", $g2Data, "--checkpoint", $g1.candidate.weights)
$experiment = "Cards/artifacts/fitting/kernels-repeat"
& $python -B "$((Split-Path $suite))/compare_fitting_kernels.py" @inputs `
    --threads 1 --batch-size 16 --scan-shards 3 --repeats 3 --output "$experiment"
& $python -B "$((Split-Path $suite))/benchmark_fitting_storage.py" measure @inputs `
    --threads 1 --shards 2 --batch-size 16 --repeats 3 --output "$experiment/storage.json"
```

The recorded run is under `$recorded/20261213-kernels`.
To preprocess the entire G2 dataset, prepare a separate archive with the
same training and validation rows.

```powershell
$dictionary = "Cards/artifacts/fitting/g2-dictionary"
& $python -B "$((Split-Path $suite))/benchmark_fitting_storage.py" convert `
    --library $library --data $g2Data --codec dictionary --output $dictionary
```

Use the prepared directory as `--data` for `train_native.py train`.
Add `--fit-kernels combined` to a direct fit or future `learn_native.py`
run. The learner continues to generate its regular dataset format. The
converter handles preprocessing separately.

### Baseline after the active run finishes

```powershell
$inputs = @("--library", $library, "--data", $g2Data, "--checkpoint", $g1.candidate.weights)
$replay = @("--replay-data", $g1.dataset)

# One complete epoch using Generation 2 data, Generation 1 replay and warm weights.
& $python -B $suite sweep @inputs @replay --sweep single --epochs 1 `
    --threads 1 --batch-size 64 --mix-shards 4 --output "$out/baseline"

# Matched comparison with array packing and shared semantics.
& $python -B $suite sweep @inputs @replay --sweep single --epochs 1 `
    --threads 1 --batch-size 64 --mix-shards 4 --fit-kernels combined --output "$out/combined"

# Trace one update per game stage. Late positions favor high relation counts.
& $python -B $suite probe @inputs --threads 1 --batch-size 32 `
    --scan-shards 12 --output "$out/numpy-line-profile.json"
```

Run the four matched lanes with the verified dictionary archives. Add
`--cache-mib 256 640` for two cache lanes, or change `--epochs` to 3 for
the multi-epoch comparison.

```powershell
& $python -B $suite matrix @inputs @replay --encoded-data "$verified/g2-dictionary" `
    --encoded-replay-data "$verified/g1-dictionary" --threads 1 --batch-size 64 `
    --epochs 1 --require-parity --output "$out/full-matrix"
```

Each lane saves a profile, per-epoch weights and moments, the native
export, the validation curve and time to the best reference validation
loss. The summary checks update count and batch-order hashes and reports
numerical differences. Use the paired full-epoch results before
interpreting BLAS, batch-size, or cache effects as deployment gains.

Run the optimized threading and batch-size sweeps separately.

```powershell
$encodedInputs = @("--library", $library, "--data", "$verified/g2-dictionary", "--checkpoint", $g1.candidate.weights)
$encodedReplay = @("--replay-data", "$verified/g1-dictionary")
& $python -B $suite sweep @encodedInputs @encodedReplay --sweep threads --epochs 1 `
    --fit-kernels combined --output "$out/optimized-thread-sweep"
& $python -B $suite sweep @encodedInputs @encodedReplay --sweep batches --threads 1 --epochs 1 `
    --fit-kernels combined --output "$out/optimized-batch-sweep"
```

Use the winning thread count from the thread sweep for the batch sweep.
The benchmark preserves initialization, the original training and validation
shards, masks, and the sample seed. Batch-size changes alter sample grouping
and optimizer update counts. Compare convergence over multiple epochs after
the initial performance screen. Use unique output directories for each run.

The full-epoch `profile.json` includes wall and process CPU time per epoch,
position throughput, feature counts, process peak resident memory, and
inclusive and exclusive time for loading, validation, reconstruction,
forward, argument trees, backward, optimizer, serialization and export.
The exclusive `training_update` time covers optimizer work and gradient
clipping. CPU core equivalents express process CPU seconds per wall second.
The line probe adds timings for the inherited NumPy forward and backward
operations, including feature packing, projections and `np.add.at`.
Its line timings are inclusive and affected by tracing overhead. Use them
to locate work within a stage and use the epoch profile for throughput.

### Enable telemetry in later training runs

Add `--profile-fitting` to `learn_native.py`. Each new fit attempt writes
`fit-profile.json` alongside the optimizer checkpoint. For a direct
`train_native.py train` invocation, pass `--fit-profile PATH`. The report
is updated after each epoch. Both options are off by default.

### Generation 3 after verification

Generation 2 archived its promoted candidate with a paired score of 61%
against Generation 1. Use that candidate and its matching optimizer
checkpoint as the warm start. The two verified converted archives provide replay,
and `--fit-storage dictionary` prepares a separate fitting archive for
the newly collected G3 data. Collection still writes its original dense
format. The run manifest records both dataset paths and the fitting
settings. Run this command from the main repository root in PowerShell.

```powershell
$python = '.venv/Scripts/python.exe'
$verified = 'Cards/artifacts/worktrees/fitting-optimization/Cards/artifacts/fitting/20261213-epochs'
$run = 'Cards/artifacts/fitting/contextual-schema5-g3'
$g2Run = 'Cards/artifacts/stack-context-build/contextual-schema5-g2-g5'
$g2State = Get-Content "$g2Run/state.json" -Raw | ConvertFrom-Json
$g2 = $g2State.generations[0].candidate

& $python -B Cards/tools/learn_native.py --library $g2State.options.library `
    --output $run --initial-model $g2.model `
    --initial-checkpoint $g2.weights --initial-training-games 2000 `
    --replay-data "$verified/g1-dictionary" --replay-data "$verified/g2-dictionary" `
    --replay-generations 2 --schema 5 --stack-context entity-mean --relation-pooling mean `
    --mean-entity-groups --hidden 32 --value-objective mse --teacher puct-final-bounded `
    --cache-menus --latest-self-play --games 100 --validation-games 20 --generations 1 `
    --teacher-iterations 256 --worlds 4 --depth 12 --tiered-budgets --validation-tiered-budgets `
    --epochs 20 --patience 4 --min-delta 0.001 --mix-shards 4 --value-only-per-seat 4 `
    --turn-limit 50 --decision-limit 8000 --mask-cutoffs --shard-size 10 --jobs 6 `
    --game-timings --arena-iterations 128 --pairs 10 --min-pairs 40 --seed 172000000 `
    --fit-kernels combined --fit-storage dictionary --profile-fitting
```
