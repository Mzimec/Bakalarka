# P40b — sparse inference, bounded benchmarking

Apply after P40. Build with `-DCARDS_INFERENCE_AVX2=ON`.
No model-format, candidate-generation, search-budget or training-target change.
The default build still uses FP64. A model can select mixed mode 1 (FP32
projection weights and accumulation), or mode 2 (also float activations) via
the native setter. Both preserve FP64 pooling/output heads and the existing
sparse features, deck cache, semantic projections, endpoint cache and
state reuse across chunks. H32 is deliberately the only mixed-mode width.

## Fixed real-input replay

`benchmark_fast_inference.py` samples the first chunk of actual optimized
model calls from short strict search games. Each selected borrowed sparse
graph is evaluated with FP64, mixed32, mixed32+tanhf on **identical inputs**
with warmed workspaces and rotated timing order. The original FP64 model
drives collection. The capture stride is implemented natively; unselected
calls are not replayed. Collection stops as soon as the requested number
of samples is captured; the intentional strict search rejection is not a
game loss. Only the first chunk is sampled, not later state-reuse chunks.
Report median timings, maximum absolute errors, and top-1 agreement.

GPU replay uses the native sparse relation requirements, sparse argument
rows, precomputed semantic table, and cached deck embedding sums. Combine
CSR feature payloads and references into one contiguous host upload;
reuse device weights and endpoint/semantic projections; transfer all
outputs back together. The GPU stage measures host batch assembly,
upload+forward+download, and already-resident forward separately.
The original P40 dense GPU route is not used. NumPy/SciPy is an algebra
control; CUDA uses CuPy/cupyx sparse matrices.

GPU replay is an optimistic screening measurement: copying native callback
buffers and queue latency are not included. It also compares against serial
native forward, not all CPU workers. GPU gains in replay do not establish
end-to-end gains. Optional `--gpu-live-games 8` attempts a short paired
workload only if an attainable batch passes numerical tolerance and achieves
at least 1.2x the fastest serial native kernel including host packing and
transfers. For that hybrid live smoke, only complete menus in the configured
range (default 8–128 actions) are offloaded. Smaller/larger menus and value
leaves stay on the selected native CPU mode. Board encoding is shared,
cached decks are preserved, and an offloaded menu uses exactly one chunk;
no action is pruned. Failed external inference rejects strict search.
Python still mediates the experimental GPU queue; no GPU or mixed precision
backend is automatically promoted.

Optional `--live-games 2` times three native numerical modes end-to-end on
the same seeds and records traces, reports and trajectory throughput.
Numeric agreement is not playing-strength agreement: near ties can change
search paths. Run a proper arena before using mixed precision for a major
training run. To explicitly opt into mode 2 in a subsequent production build,
use `-DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2`.
Mode 1 is also available; default 0 preserves FP64.

## Runtime bound

The public command starts one child process, collects/checkpoints every 16
samples, and checkpoints each native or GPU lane. By default it stops that
child after 120 seconds, including GPU initialization, compilation and live
smokes. A timeout preserves the last completed stages and reports
`status: "timeout"`; it is not interpreted as a speed or parity result.
Use a fresh output directory for each run. All results are in summary.json.
CUDA remains optional; no CUDA compiler/runtime is required for native tests.

Local validation (synthetic H32, same live engine): mixed32+tanhf 1.69x
forward on 256 sampled requests and 1.52x on two capped live games in
one run; exact traces can differ. Sparse NumPy algebra matches native
FP64 within 2e-4. CUDA hardware was not available locally.
