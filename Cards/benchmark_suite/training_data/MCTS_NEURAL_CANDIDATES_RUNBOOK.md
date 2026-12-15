# P2.1a — neural compound candidate slates (screen)

Modes 0–2 are unchanged. Strict modes 3 (`neural`) and 4 (`neural-macro`) use
actor-visible policy logits over the canonical atomic menu. At roots, scores
are computed once on the real observer's information set, then reused for
admission of each determinization. Interior menus use the current actor's
sampled information. The ordinary strict inference error mechanism applies.

Combat uses a bounded exact top-K of the product of independent per-card
logits, with canonical tie breaking. Small products are exhaustive. This is
not a learned joint combat distribution and does not apply Gumbel noise yet.
Noncombat menus retain up to 64 highest-scoring atomic choices. The engine's
canonical auto-payment stays available for retained casts/activations. Up to
64 total proposals are allowed, including existing rule-valid unscored
payment alternatives. A base action splits its prior mass across retained
payment plans; this is NOT a learned conditional payment policy. The cap
may omit legal choices. In particular, top-K can miss an important low-prior
action. Do not equate root coverage of the slate with rules-menu coverage.

Mode 4 additionally omits basic-land tap actions in empty-stack priority
windows that offer a priced strategic action. This is a deliberately
separate action abstraction, not exact equivalence: pre-floating mana and
some mana-trigger interactions can be lost. Other mana actions remain.
Neither mode invokes strategic candidate ranking or a material fallback.
The ordinary engine payer still makes its rule-valid canonical choice.

Use the untrained-for-new-features compound model to isolate the post-pregame
change (old opening policy in both seats). With the pregame export, both
seats instead search opening decisions with their respective mode. Do not
compare the two experiments as if only the model hash had changed.

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p21a-neural-candidates-build'
$dll = "$build/Release/cards_priority.dll"
$compound = 'Cards/artifacts/fitting/p12b-compound-move/compound-untrained.pv'
$out = 'Cards/artifacts/fitting/p21a-neural-candidates'
cmake --preset msvc-x64 -B $build -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority cards_priority_test --parallel 4
& "$build/Release/cards_priority_test.exe"
& $python -B "$suite/benchmark_neutral_candidates.py" --library $dll --model $compound --output "$out/smoke" --lanes neural neural-macro --iterations 32 --pairs-per-matchup 1 --require-clean
& $python -B "$suite/benchmark_neutral_candidates.py" --library $dll --model $compound --output "$out/full" --lanes neural neural-macro --iterations 128 --pairs-per-matchup 2 --require-clean
```

Compare modes against Ranked and the archived Atomic/Sampled experiment using
matched game schedules; report cutoffs separately and distinguish fixed
iterations from equal-time evaluation. Report mana actions, search calls,
policy inferences, elapsed time and retained root width. A full P2.1a still
needs learned conditional payment/compound policy supervision and validation
with a trained model. Existing root targets are marginals, not complete plan
labels. The new CLI modes are experimental and the generation promotion gate
remains blocked. Do not launch a long learning run on these slates yet.
