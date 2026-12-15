# P1.3a — neutral candidate construction

This experiment isolates candidate construction from the already-tested strict
policy/value evaluator. It does not change model weights, training targets,
information-set identity, terminal rewards or the legacy opening policy.

| Mode | Legal noncombat menu | Combat declarations | Mana proposals | Strategic ranking |
|---|---|---|---|---|
| 0 ranked | existing filtered menu | existing ranked plans | existing ranked payments | existing |
| 1 atomic | full rules menu, canonical folding | atomic steps | ordinary rules payment and explicit mana actions | none in candidate construction |
| 2 sampled | full rules menu, canonical folding | exhaustive if small, seeded slate otherwise | optional unscored payment prefixes in addition to original actions | none in candidate construction |

Concede is excluded in all modes. The automatic rule-valid payment mechanism,
canonical equivalence, action order and sampled-world admission are retained.
Mode 2 reuses the bounded combat generator's reserved extremes and seeded
random proposals; it never scores proposals with CombatOrdering. It is not
yet a learned generator of complete declarations. All resulting menus are
scored by the neural policy as before. Mode 2 keeps the original eight priced
request and 256 total proposal limits for adding payment alternatives, not for
removing atomic moves. Other compound requests remain atomic in modes 1/2.
The width of a noncombat menu is deliberately not capped before neural
inference: this exposes the cost/coverage tradeoff and avoids ranking or
throwing away actions based on a handcrafted evaluation. Full legal menus can
be expensive. Gumbel selection will be investigated separately.

Both seats must use strict Schema 5 bounded neural PUCT. The new
`cards_play_neutral_candidate_match` takes two mode integers; old exported
functions and struct layouts are unchanged. Strict inference errors abort
before committing a rejected root. Pregame still uses the original policy;
this is not an end-to-end heuristic-free agent. Training integration and
learned opening features are deferred until the candidate modes are measured.

## Run (PowerShell from the repository root)

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p13a-neutral-candidates-build'
$dll = "$build/Release/cards_priority.dll"
$compound = 'Cards/artifacts/fitting/p12b-compound-move/compound-untrained.pv'
$out = 'Cards/artifacts/fitting/p13a-neutral-candidates'
& $python -m pytest -q "$suite/test_neutral_candidates.py" --basetemp=.pytest_tmp
cmake --preset msvc-x64 -B $build -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority cards_priority_test --parallel 4
& "$build/Release/cards_priority_test.exe"
& $python -B "$suite/benchmark_neutral_candidates.py" --library $dll --model $compound --output "$out/smoke" --iterations 32 --pairs-per-matchup 1
& $python -B "$suite/benchmark_neutral_candidates.py" --library $dll --model $compound --output "$out/full" --iterations 128 --pairs-per-matchup 2 --require-clean
```

The smoke uses 40 games per candidate mode, plus two mode-zero control runs.
The full screen uses 80 games per mode: two seed repeats per matchup, both
starters, and both assignments of neutral vs ranked to seats. Both sides
have identical weights, search depth, sampled-world and trajectory budgets.
It is not equal compute time. Run one lane separately using `--lanes atomic`
or `--lanes sampled` with a fresh output directory if needed. No cache
changes unless explicitly requested via `--no-cache`.

Inspect `parity.json`, `summary.json` and the raw per-lane JSONL files. The
mode-zero trace must reproduce the existing strict ABI. `--require-clean`
fails on rejected inference, invalid calls, other native failures or committed
fallbacks, after writing reports. Turn/decision limits are separate censored
outcomes, not errors and not draws. Only complete mirrored pairs contribute
to the paired score; the all-scheduled score bounds include all omitted games.
Timing includes committed searches only, not the failed search that terminated
a match. Root coverage is the fraction of reported candidate edges visited;
it is not coverage of all combinations of a whole combat or all legal plans.
No statistical promotion or new training is intended from this small screen.
