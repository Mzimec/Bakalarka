# P49b: compact exact inputs and direct cache comparison

P49 saved neural forward requests but its full input snapshots made the measured
search slower. P49b changes the existing opt-in `infoset-cache` and
`infoset-cache-root-view` implementation, preserving the original default,
expansion frontier, depth, opening controls and exact reuse requirement.

## Changes

- Hits compare the freshly encoded buffers directly with retained input bytes.
  There is no temporary serialized snapshot on a hit.
- Dense feature rows use one nonzero bit mask per 64 values followed by exact
  nonzero bit patterns. Signed zero and NaN payloads remain distinct.
- Reference columns store a constant once, or use checked 32-bit entries where
  possible, falling back to exact 64-bit storage. Sparse feature columns and
  requirement references retain their native integer widths.
- Cold entries capture normal encoder output in a reusable scratch buffer and
  retain an exact-size copy. The scratch buffer's spare capacity is reused by
  later admissions rather than being retained separately at every node.
  A write cursor grows this buffer in blocks; individual fields do not resize
  or zero-initialize it. Readers use bulk byte comparisons for zero regions.
- Each policy request performs one information-cache map lookup. A mismatch
  stops input comparison and skips remaining comparison-only action encoding.
  Already encoded single-chunk actions can feed the ordinary fallback forward.
- The retained-entry budget is 8 MiB per search. Immutable deck embeddings remain
  pinned instead of copied. The 16 MiB compact trial admitted about 11,000 extra
  entries in white/blue for only 175 additional hits; the smaller budget avoids
  paying capture and retention costs for so many entries that are never reused.

This still encodes board and action features before admitting a hit. It does not
trust the information identity alone or skip equivalent-input validation.

## Diagnostics

The original eight cache counters and their ABI remain unchanged. The new
`cards_native_model_information_cache_mismatches` getter returns eight counters
for the first differing section: canonical actions, state, entities, relations,
deck identity, sparse requirements, action features and layout. Python reports
them as flat `mismatch_*` fields and checks that their sum equals
`input_mismatches`. Both sets reset when the cache is configured.

Mismatch classification identifies the first discrepancy, not every difference
in a request. A mismatch continues to use ordinary inference.

## Reproduction

```powershell
cmake -S Cards/native -B p49b-information-cache-build -DCARDS_INFERENCE_AVX2=ON -DCARDS_INFERENCE_MIXED_MODE=2 -DCARDS_INFERENCE_REUSE=ON -DCARDS_INFERENCE_REUSE_LEVEL=1
cmake --build p49b-information-cache-build --config Release
ctest --test-dir p49b-information-cache-build -C Release --output-on-failure
$env:P49_NATIVE_LIBRARY = (Resolve-Path p49b-information-cache-build/Release/cards_priority.dll).Path
./.venv/Scripts/python.exe -m pytest Cards/benchmark_suite/training_data/test_information_cache.py -q
```

Preserve the previous P49 DLL to compare implementations in the same process.
The fixed-work audit accepts an optional `--reference-library`; it checks all
three profiles against the same behavior reference and reverses their order on
alternate repetitions. Only the new cache is used in the separate full-hit
verification run:

```powershell
./.venv/Scripts/python.exe Cards/benchmark_suite/training_data/benchmark_information_cache.py --library p49b-information-cache-build/Release/cards_priority.dll --reference-library p49-information-cache-build/Release/cards_priority.dll --model Cards/artifacts/fitting/p13b-neural-pregame/pregame-untrained.pv --roster-summary Cards/artifacts/fitting/p48-opening-control/summary.json --output Cards/artifacts/fitting/p49b-fixed-audit
```

## Validation

All 13 P45--P49 Python regression tests and all five CTest tests passed. The new
standalone native test checks random exact values, zero-mask boundaries, signed
zero, NaN payloads, reference-width boundaries, altered values, every truncated
snapshot prefix and trailing bytes. Integration tests compare both expansion
perspectives in FP64 and mixed precision, including recomputation of cache hits.

## Completed 8 MiB audit

Results are in `Cards/artifacts/fitting/p49b-information-cache-8m/summary.json`;
`comparison.json` contains the derived per-search and per-node table. All three
versions ran in the same process, on identical games from two matchups, twice
with reversed profile order. Each search used 512 trajectories. Time below is
the sum of per-matchup median candidate search times, excluding opening work.

| Version | Nodes : trajectories : physical forwards | Forwards/search | Matched search time | Time vs uncached |
| --- | --- | ---: | ---: | ---: |
| Infoset Expansion, no policy cache | 1 : 1.945 : 1.889 | 497.27 | 11.628 s | baseline |
| P49 exact cache, 16 MiB | 1 : 1.945 : 1.436 | 377.95 | 11.850 s | +1.90% |
| P49b compact cache, 8 MiB | 1 : 1.945 : 1.436 | 378.07 | 11.675 s | +0.40% |

All versions averaged 263.27 information nodes including the root per search.
Policy/value forward requests per information node were 1.456 without a policy
cache, 1.00418 with P49 and 1.00412 with P49b. Additional cutoff value requests
explain most of the gap between this and the total-forward ratio.

P49b used 49.5% fewer cumulative accounted retained bytes than P49. Mean accounted
entry size fell from 46.18 KiB to 23.66 KiB. Timing-run hits were 44,530 for P49
and 44,536 for P49b. Total forwards differ slightly beyond policy hits because
the existing separate-value memo uses address-dependent slot selection.

The observed 1.48% time reduction against P49 is small compared with run-to-run
variation; it does not demonstrate a reliable speed win over uncached search.
In particular, the earlier P49 +14.6% result came from another session: this
same-session old/new/control comparison should be used for the current claim.
The 16 MiB compact trial (`p49b-information-cache-final`) was 6.15% slower than
P49 in its own session; admitting many more cold entries did not pay for itself.

All action traces, match reports, tree growth and leaf counters agreed. Separate
verification recomputed 22,268 hits with zero output differences. All 30 input
mismatches had their first differing section in entity encoding; canonical
actions and state features matched. Later sections are not diagnosed after the
first mismatch. This does not yet distinguish entity ordering from entity
feature differences, so the information identity alone remains insufficient as
an exact cache key.

The profiles remain opt-in. The remaining architectural cost is encoding the
inputs before a hit can be accepted. A lookup before encoding needs a cheaper,
complete input identity; merely retaining more nodes or removing the equality
guard is not supported by these results.
