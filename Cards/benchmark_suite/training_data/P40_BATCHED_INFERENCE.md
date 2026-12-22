# P40 — inference acceleration, before large-scale training

Keep the same schema-5 frozen model, search settings, candidate generation,
legal menu, and game seeds. This experiment separates two changes:

* Native opt-in AVX2 FP64: four independent output lanes per vector,
  no reduction reordering or FMA; retains the production sparse feature
  path, projection cache and deck cache. The default binary remains portable.
* Opt-in batched FP32: NumPy for correctness testing, CuPy for CUDA. The
  native model exposes a synchronous forward hook. Multiple independent
  matches share one worker and immutable GPU weights. A bounded queue
  collects requests; each GPU batch contains disjoint graph indices.
  Tree arguments are evaluated bottom-up. The CPU still generates actions
  and performs MCTS. No candidate pruning, training, or model format change.

The hook is experimental and used by this benchmark only. It is not enabled
by default or automatically installed in training/self-play collectors.
Only configure or detach it while no matches use that model. It borrows
buffers until callback return. Failed callbacks are rejected by strict
search rather than accepted as an evaluation.

## Predeclared metrics

1. Numerical control: logits, state value, and state embeddings against
   native dense FP64 on the exact same input batch; tolerance 2e-4.
   Also record top-1 agreement, excluding zero/one-action menus.
2. End-to-end throughput: trajectories/s, games/min, and neural evaluations/s
   with the same match seeds, budgets, limits and worker count. Compare
   native and GPU at each worker count separately. Include CPU feature
   encoding, host/device transfers, queue waits and search overhead.
3. Queue utilization: request count, number of batches, mean/max batch
   size, worker seconds. Record raw per-game workload and traces.
4. For native AVX2, compare exact action-trace hashes and reports on
   identical seeds and budgets. No automatic promotion if they diverge.

## Limitations

The initial GPU interface uses dense exported features; it does not yet
reuse the native sparse relation/argument projection or cached deck
embeddings. It also recomputes the board per action chunk, so GPU speedup
is a hypothesis, not a result. In particular, single-game low-batch
inference is likely to lose to native CPU. The number of simultaneous
requests is bounded by the number of active matches (each search is
synchronous); increasing max-batch alone cannot improve utilization.
FP32 changes floating-point summation, and a tiny error can change MCTS
decisions. Use an arena before promoting a new numerical backend.
CUDA is optional: no CUDA dependency in the native library or default tests.
