# R1-N: Experimental typed result storage

This component is independent of the installed bytecode VM and its continuation
ABI. It makes the storage contract concrete so a later integration can be
measured and reviewed before changing any position, snapshot, or model layout.

## Compiler contract

`plan_result_layout(program, target_collection_capacity=..., word_budget=...)`
consumes the binding analysis from R1-M. The planner allocates the union of
locals used after explicit suspensions and binary results assigned on resume.
Every suspension has a separate live mask and optional result slot. Slots with
no persistence requirement get no payload storage. Query members and narrowed
live values remain expression-local. The external target collection uses
logical slot 32; a collection live across a suspension requires an explicit
capacity (1–32). Unsupported persistent types fail closed rather than becoming
untyped integers.

`emit_result_layout_cpp(layout, name)` emits descriptors named
`r1_result_<name>` and `r1_result_<name>_sites`, with compile-time validation.
Suspension paths retain semantic statement order. They are **not** bytecode
program counters; an integration must establish that mapping separately.

## Storage contract

The isolated C++20 header `native/rules/typed_result_frame.hpp` implements
`Frame<WordCapacity>`, with an exact bounded word budget (up to 128 64-bit
words). The frame owns a validated descriptor so offsets cannot become invalid
through accidental mutation of the caller's layout. It uses no heap allocation.

| Kind | Payload words | Representation |
| --- | ---: | --- |
| Bounded signed integer | 1 | Canonical encoding of [-1,000,000, 1,000,000] |
| Boolean | 1 | Exactly 0 or 1 |
| Player identity | 1 | Non-sentinel unsigned 32-bit identity |
| Nullable object identity | 1 | Index + generation, or canonical null |
| Ordered collection | 1 + capacity | Length and unique non-null object identities |

An initialized bit distinguishes unset slots from zero, false, null or an
empty collection. Wrong-type writes, overflow and invalid collections return
failure without changing the prior value. Generation-qualified identities
are snapshots, not proof the object is still live; a host must revalidate
identity/generation before every dereference. The collection contract preserves
order and uniqueness of full (index, generation) identities.

The continuation image stores a format-tagged layout fingerprint, initialized
mask and the exact fixed-size payload. Capture requires every live slot to be
initialized and clears all dead words. Restore checks the expected mask, layout
fingerprint, value domains, collection membership and canonical padding before
committing the image. A resumer supplies the fresh decision result separately.
The fingerprint is a schema guard, not a program ID or cryptographic
authentication; bind the image to the correct program and suspension site
outside the frame.

The component is tested in isolation and with compiler-generated descriptors.
It does not yet support new first-class collection expressions in the semantic
language, and the installed VM still rejects object or target-collection
continuations. No catalog definitions, production tables, model schema or
position ABI are changed.

## R1-O: Source-to-bytecode suspension sites

The bytecode backend now records a `SuspensionOffset` for every explicit
choice statement. It carries the original resolved statement path, choice
instruction offset, immediate successor (resume offset), choice kind and
operand. Statement traversal retains paths through nested sequences and
branches while folding expression subtrees. Compilation validates a
one-to-one mapping between semantic suspension sites and emitted choice
opcodes, all before the main halt; appended query fragments cannot suspend.
The installed VM already uses this successor convention. The production
`emit_cpp` and semantic graph formats are unchanged.

`plan_continuations(program, **layout_options)` combines these offsets with
the R1-N frame plan. A version-tagged 128-bit content ID (derived from SHA-256
of canonical compiled code, side tables and layout) distinguishes differently
compiled programs, even when their names, layouts or suspension masks match.
`emit_continuation_cpp(program)` emits the frame and explicit native site
descriptors; include `native/rules/bound_continuation.hpp` before using them.
The emitter is intentionally separate from production catalog generation.

The native helper captures only at a described choice PC. Resume requires
the expected program identity, site index, successor PC and valid saved frame,
and exactly the presence/absence of a binary result specified by the site.
Invalid input does not mutate the receiving frame. The host must supply the
expected metadata and ensure that a choice really suspended, that a response
belongs to the current pending request, and that one response is consumed only
once. The content ID is a compatibility guard, not an authenticator or a
request nonce. The descriptors are immutable generated data in intended use.

The native VM, continuation serialization, position ABI and runtime opcode
admission remain unchanged. The new planner intentionally calls the current
compiler, retaining its object-local and collection suspension restrictions.
The independent typed frame still supports those types, but integrating it
requires replacing the existing VM persistence path and adding host lifetime
and snapshot tests. The standalone proof here does not execute host effects
or enable additional catalog entries.

## R1-P: Execute and resume a typed scalar session

`native/rules/typed_scalar_session.hpp` is an opt-in adapter around the
existing bytecode evaluator, not a second interpreter. It validates that the
generated program, scalar layout and suspension descriptors agree on lexical
slots, result destinations, main halt and all choice PCs before execution.
The program and descriptor lifetimes must outlive the session and their
referenced tables must remain immutable. The validation is structural; the
program ID is trusted compiler metadata, not a runtime hash of native code.

The adapter exposes `TypedScalarSession<N, Host>`, where `N` equals the
compiler's `word_count`. A caller supplies a unique, nonzero execution identity
for each logical session. `start()` runs once; `resume(token, optional_bool)`
accepts only the current pending request and appropriate result shape. Both
return true when a segment executed (possibly suspending again) and false for
a rejected request. The session progresses through ready, running, waiting,
complete or failed; it cannot be copied or moved to duplicate a pending request.

Each segment constructs a fresh existing `Machine<Host>`. At a real pause,
the adapter uses the existing scalar capture API as a transient bridge,
copies only the site's live values into the typed frame, and discards the
machine and bridge. Resumption reconstructs a fresh machine from the typed
checkpoint and assigns the decision result before executing the saved
successor. Dead words are canonicalized away, and no evaluator or legacy
continuation object persists between segments. The current backend's scalar
domain is enforced, including boolean and identity range checks.

Request tokens consist of the caller-provided execution identity and a
monotonic sequence of *actual* suspensions, not static site indices. This
distinguishes skipped/inline choices and rejects earlier or foreign replies.
Once execution begins, the pending request has been consumed; reentrant
start/resume attempts are rejected. Host exceptions and checkpoint failures
terminate the session and propagate; no segment is retried and no host effects
are rolled back. The caller still owns external effects, response payload
validation, execution-ID allocation, and transaction/undo behavior.

The native probe runs compiler-generated synthetic programs with a recording
host, compares both branching paths against the legacy evaluator, changes
host inputs while paused and exercises zero-live-slot frames, choices that
complete inline, mixed inline/deferred paths, duplicate and foreign requests,
incorrect result shape, reentrant requests, descriptor disagreement and host
failure. The session is intentionally in-memory and scalar-only: durable
snapshot import/export, object and collection execution, and production
position/undo integration remain outside this milestone. No production
interpreter, opcode set, rule definitions, generated tables, or ABI are changed.
