# P49: exact information-node policy/value cache

The current implementation includes [P49b](P49B_COMPACT_INFORMATION_CACHE.md),
which replaces temporary hit snapshots with direct comparison and compact input
storage. The P49 measurements below describe the earlier implementation.

Opt-in profiles `infoset-cache` and `infoset-cache-root-view` preserve the P47
information-expansion frontier, depth, world scheduling and P48 opening controls.
Existing profiles and the default remain unchanged.

## Reuse contract

Each search owns a prediction cache shared by its sampled worlds. Lookup uses
the acting player's information identity. A hit additionally requires an exact,
lossless comparison of the ordered canonical atomic actions and actual encoded
kernel inputs: viewer, state/entity/relation rows and reference columns, deck
embeddings, sparse requirements, action and argument rows and sparse argument
features. Floating-point comparisons retain every bit, including signed zero.
Model weights, precision and encoder configuration are fixed during a search.
Immutable model-owned deck embeddings are compared by shared-object identity
and pinned by each entry, rather than duplicated in every input snapshot. This
is a sufficient exact check; equal contents in different objects safely miss.

Only logits and the actor-view value are reused. Physical actions, compound
menus and their normalization are still constructed in the current world.
An input mismatch performs ordinary inference and retains the original entry;
it does not assert that every shared information node has an identical encoding.
Root-view values at opponent expansions still use the separate root-view path.
Cutoff value memoization is unchanged.

Retained entries have a 16 MiB accounted budget per search, including reserved
input storage, output storage and an allowance for map entries. Full capacity
closes admission of new entries for the remainder of that search; existing hits
remain available. New keys then bypass snapshot construction and use ordinary
inference, without an early search stop. Temporary encoder and
comparison buffers are separate from that budget. Cache hits clear the borrowed
state embedding; this path is restricted to expansion searches without embedding
observers, replay or external inference.

The exact check still encodes the board and actions. It saves neural forwards,
not all inference-related work. New keys capture inputs during normal encoding.
Existing keys compare a preflight encoding; menus of at most 32 atomic actions
reuse that encoding on mismatches or verified hits. Larger existing-key menus
are re-encoded in bounded chunks when a forward is required.
Measure total search time before adopting this profile.

## API and accounting

`cards_native_model_set_information_cache(model, enabled, verify)` must be called
on a quiescent schema-5 model after selecting expansion mode 3 or 4. Disable the
cache before switching to a legacy expansion mode. Configuration resets counters.
Verification recomputes every hit and checks logits and value bit-for-bit.

The eight counters are requests, hits, input mismatches, stores, capacity
bypasses, verified hits, verification failures and cumulative accounted stored
bytes. The last counter sums allocations across searches; it is not peak memory.

Policy counters remain *logical* requests so the existing frontier and policy
accounting identities retain their meaning. In particular, `policy_on_known_nodes`
includes satisfied cache requests. New reports expose `physical_policy_calls`:

    physical_policy_calls = policy_calls - cache.hits + cache.verified
    physical_search_forwards = physical_policy_calls + physical_value_only_calls

These are request-level forwards using the existing P45 convention, not a count
of individual action chunks. Verification runs do not claim saved forwards.

## Validation and timing

Build with the same inference settings as P48:

```powershell
cmake -S Cards/native -B p49-information-cache-build -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p49-information-cache-build --config Release
ctest --test-dir p49-information-cache-build -C Release --output-on-failure
$env:P49_NATIVE_LIBRARY = (Resolve-Path p49-information-cache-build/Release/cards_priority.dll).Path
./.venv/Scripts/python.exe -m pytest Cards/benchmark_suite/training_data/test_information_cache.py -q
```

The regression compares baseline, cached and verified-cache games at a fixed
trajectory budget, for both actor-view and root-view variants, in FP64 and mixed
precision. It checks action traces, reports, tree growth and leaf counters,
exercises exact-hit verification and rejects invalid configuration.

`benchmark_information_cache.py` compares identical fixed-work games using a
saved P48 summary's rosters. It alternates baseline/cache order across repetitions,
checks behavior parity, then independently verifies every cache hit. This is a
timing audit, not a strength arena:

```powershell
./.venv/Scripts/python.exe Cards/benchmark_suite/training_data/benchmark_information_cache.py --library p49-information-cache-build/Release/cards_priority.dll --model Cards/artifacts/fitting/p13b-neural-pregame/pregame-untrained.pv --roster-summary Cards/artifacts/fitting/p48-opening-control/summary.json --output Cards/artifacts/fitting/p49-fixed-audit
```

For subsequent equal-clock strength evaluation, `benchmark_timed_search.py`
accepts both new profiles and retains `--opening-iterations 512`. Use fresh seeds
and keep that experiment separate from depth changes.

## Local results (2026-12-21)

Final build: 13 Python tests passed across P45--P49, and all four CTest tests
passed. The fixed-work audit is saved in
`Cards/artifacts/fitting/p49-information-cache-optimized/summary.json` with
model, DLL and driver digests. It uses the same model digest as P48, fresh seeds,
four worlds, 512 trajectories, depth 12 + settlement 8, fixed 512-trajectory
openings, two matchups and two timing repetitions with alternating profile order.

| Matched candidate search work | Infoset Expansion | Infoset Cache |
| --- | ---: | ---: |
| Sum of per-matchup median search times | 15.055 s | 17.247 s |
| Physical forward requests, all timing repetitions | 185,934 | 141,289 |

Forward requests fell by 24.0%, but search time rose by 14.6%. This small audit
does not establish general performance or playing strength. Do not promote the
cache profile as a speed improvement. Exact-input encoding, serialization and
retention remain costly; the bounded cache also declined 14,174 admissions per
combined pair of games. `stored_bytes` is cumulative allocation, not resident
memory. Separate value-memo hit counts can vary with its address-dependent slot
selection even though fixed-work decisions remain identical.

All timing and verification games preserved action traces, match reports, tree
growth and expansion/terminal/cutoff accounting. Independent verification
recomputed 22,265 cache hits with zero output differences. Thirty requests in
white/blue shared an information key but failed the input/deck-identity comparison
and correctly used ordinary inference. Therefore using only the information key
without an equivalence guard is not justified by this audit.

The next optimization should reduce input-equivalence and storage cost and
diagnose those mismatches, while retaining this exact mode as an oracle. Changing
depth or dropping input checks would be a separate experiment, not evidence that
this cache is already faster.
