# P58c Incremental information view

Frontier now reuses the observable card layout between position updates when the existing undo journal proves its inputs are unchanged. The cache contains canonical card references, stable public-card order, hand and library counts, and each seat's hand-digest prefix. It belongs to one copied trajectory view initialized from the corresponding admitted world. Restoring that world discards the trajectory view and its journal cursor.

The full layout builder is used at initialization and when a mutation may invalidate the projection. The dirty test checks card count, zone bitsets, token metadata and revisions, and copied definitions. Physical roster definitions and owner masks are fixed within a sampled world. A scry boundary always takes the full path because it may assign temporary private library addresses. A change to a tap, mana, life, phase, or stack field can still trigger other rule effects. Every journal write is checked, so an effect that moves or replaces an object selects the dirty path independently of the action kind.

The public digest still reads current rules, combat state, visible card attributes, stack and pending triggers. The private digests still read current owner-specific library knowledge, scry and draft state. Both histories receive exactly the same observations and announcements in the same order. Rules execution uses the concrete sampled position. The optimization adds neither deferred announcements nor a new rule-event interface.

Frontier retains the previous lazy refresh points for forced passes. The view cursor advances only when an observation commits, so a later refresh checks all writes since the preceding observation, including deferred passes. Compound actions keep their per-atomic observation points. The existing terminal and depth behavior is preserved.

## Verification

The diagnostic build supports `CARDS_FRONTIER_FULL_VIEW=1` for full reconstruction and `CARDS_FRONTIER_VERIFY_VIEW=1` for differential verification. The latter compares pre-update copies fed through both paths and checks both histories, card references, token revisions, public-hand bits and library knowledge. It also checks deferred nonterminal boundaries on disposable copies so verification does not add recall events. The frozen corpus audited every selected root and all three fixed trajectory counts. Exported features, legal actions, logits, values and full selected macro-action sequences match P58b's audited behavior. The native priority fixtures additionally check actual rule transitions by replaying the same action twice with apply/undo between attempts, covering triggered effects, replacement effects, combat and zone movement. Fifteen native-backed Python regressions also pass.

## Measurements

The matrix runs five blocks concurrently on different physical cores of the same host, with one logical processor per core. Each block keeps P57, P58, P58b and P58c on the same core and varies the order across blocks. This measures a loaded host and controls core placement within each block. It is not a single-core idle-machine comparison. Each pass uses all 48 original positions at 128, 512 and 2,048 trajectories and at 25, 100, 500 and 1,000 ms. Timing instrumentation is disabled for throughput. Extended budgets can finish early under the existing menu-cache limit, so throughput divides by measured native search time.

The new profile splits observation into the dirty journal scan, layout rebuild or reuse, public digest and private digest. The inclusive observation timer includes all of those components. The unused-layout timer is a reuse counter and its small measured duration primarily reflects instrumentation. Ratios divide update count by trajectories, simulated macro-actions, or expansions as indicated. The artifacts include per-position results and retain absolute pass-to-pass variation.

Reproduce with `run_frontier_matrix.py --p57 DLL --p58 DLL --p58b DLL --p58c DLL --corpus CORPUS --output DIR`. The P58b library used in the matrix is its final attribution build, with attribution inactive. P58c retains the two original view paths in the same binary for differential replay.

## Results

Median aggregate new information nodes per measured search second. The last column is the median of the five within-core P58c/P58b throughput changes. It need not equal the ratio of the two independently aggregated medians.

| Budget | P57 | P58 | P58b | P58c | Paired change vs P58b |
|---|---:|---:|---:|---:|---:|
| 128 trajectories | 5,215 | 5,649 | 6,089 | 6,255 | +1.6% |
| 512 trajectories | 5,009 | 5,733 | 6,019 | 6,227 | +3.6% |
| 2,048 trajectories | 4,759 | 5,355 | 5,768 | 5,939 | +2.3% |
| 25 ms | 5,554 | 6,523 | 6,753 | 6,746 | +2.5% |
| 100 ms | 5,316 | 6,123 | 6,427 | 6,598 | +2.6% |
| 500 ms | 4,909 | 5,647 | 5,843 | 6,016 | +2.7% |
| 1,000 ms | 4,645 | 5,373 | 5,578 | 5,818 | +2.6% |

The 1,000 ms cache guard stopped a median 14.6% of P58c roots early. The reported rate still uses actual elapsed search time. All 20 passes matched the same 288 fixed-work rows, counting the instrumented and uninstrumented variants, in root visits, expansion and cutoff counters, depth, sampled-world loads and reserved tree vector sizes.

| Metric at 2,048 trajectories | P58b | P58c |
|---|---:|---:|
| Complete information view (microseconds) | 2.44 | 1.78 |
| Known branching step (microseconds) | 4.72 | 3.88 |
| Novel branching step (microseconds) | 123.30 | 125.75 |
| Forward pass (microseconds) | 63.11 | 67.25 |

Information-view time fell from 25.49 to 18.60 microseconds per trajectory. The refresh frequency is unchanged at 10.43 per trajectory, 0.457 per macro-action and 10.83 per expansion. Layout reuse accounted for 70.2% of observations. The view still made zero measured allocations.

| P58c view component | Exclusive ns per component call | Calls in one profiled batch |
|---|---:|---:|
| observe_journal | 58.5 | 1,024,337 |
| observe_layout | 1,800.0 | 305,650 |
| observe_layout_reused | 39.9 | 719,908 |
| observe_public | 737.3 | 1,025,558 |
| observe_private | 192.2 | 1,025,558 |

Exclusive profiler shares at 2,048 trajectories, median across blocks: forward 36.9%, board 15.0%, observe_public 4.4%, observe_layout 3.2%, forced_step 7.2%. The forward pass remains the largest measured stage. Forced-step allocation elimination is still supported by the 2.52 requests per forced step, but a focused forward-pass profile has higher expected upside than further information-view micro-optimizations.

The initial instrumented run exposed a stale object compiled against the old profiling array size. It was excluded. The clean build passed the native fixture suite and the reported matrix.
