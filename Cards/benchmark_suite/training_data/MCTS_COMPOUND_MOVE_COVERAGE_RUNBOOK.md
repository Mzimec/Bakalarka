# P1.2b — Staged card-choice encoder coverage

Base: `2471908a3cf0651220f7cc10ed5961b46632127b` (strict neural inference).

The P1.2 report on seed 3486051400 had 37/40 clean strict games with P1.1
coverage. Three first failures were `policy/unsupported_request` (two
`choose_move`) and `policy/partial_discard` (one cleanup request). The permissive
coverage run had 59 policy fallbacks and no value fallbacks. This patch aims to
represent these requests rather than silently accepting a lossy input.

## Feature contract

Portable Schema 5 flag 32, independent of flag 16 (skipped untap). The migration
utility deliberately takes the P1.1 export and changes exactly flag 32. No weight
or width changes. Ordinary states and ordinary one-card cleanup keep their
existing features. Old exports retain their previous rejection behavior.

The underlying engine stages selections in ascending slot order and commits the
whole set at the end. `choose_move` currently means forced creature sacrifice
(program counter zero) or a forced discard in a suspended spell program.
Cleanup discard has no suspended effect. The opt-in context uses existing,
type-specific unused columns of the 122-wide base entity prefix:

| Entity type | Columns (zero based) | Meaning |
| --- | --- | --- |
| Physical card | 54, 55, 56 | selected, currently offered by exact legal staged menu, visible suspended source |
| Player | 2 | log1p(remaining choices), on the choosing player's row |
| Player | 3, 4, 5 | cleanup discard, effect discard, forced sacrifice (one hot) |
| Player | 6 | suspended discard's next program counter |
| Player | 7 | pending failed draw for that player, in a suspended choice |

Card columns 54–67 are the player-only fields of the pooled encoder; player
columns 2–53 are card-only fields. Player, card, stack and synthetic ability
entities remain distinct. The choice-family global request is 6. For effect
moves the action uses the existing card-selection feature (9), source entity
when visible, two existing card argument rows, remaining count (32), and
sacrifice indicator (33). No absolute card slot number is exposed as a feature.

Only the choosing player receives the selected and offered card indicators.
An opponent value evaluation sees the public choice type/count and any source
already visible to that viewer, not a reconstruction of private selected cards.
This is not a full representation of arbitrary suspended programs or copied
trigger facts. In particular the program counter identifies the continuation
position, not a new semantic encoding of the continuation.

## Audit of request types

Based on the native `Decision` enum, `EntityEncoder::board/action`, and the
`PooledEncoder` rejection guards at the base commit. This is a static audit, not
an assertion that every possible action menu in a supported category encodes.

| Native decision | Coverage |
| --- | --- |
| priority | Existing casts, activations, mana, lands, pass/concede; other projection guards still apply |
| attackers, blockers | Existing staged combat support |
| combat_damage | Existing extended entity support |
| discard | Existing single-card cleanup; flag 32 adds staged cleanup |
| scry | Existing request and action types |
| optional_effect | Existing request and action types |
| trigger_order, trigger_target | Existing extended entity support |
| choose_move | Flag 32 adds forced sacrifice and effect discard |
| starter, mulligan, bottom | Not supported by entity board/action; strict experiment retains legacy opening |
| replacement, replacement_order, replacement_acceptance, damage_order | Not supported by entity board/action |
| spell_target | Not supported; draft-spell projection rejected |
| entry_copy, entry_attachment | Not supported by entity board/action |

Layer changes, draft spells, extended stack bindings and other projection guards
are unchanged. Do not waive strict errors to get a complete-game count. Keep
candidate generation and opening strategy work in P1.3. The current model is an
untrained coverage export, not a new strength baseline.

## Verification on Windows

From the repository root:

```powershell
$python = '.venv/Scripts/python.exe'
$suite = 'Cards/benchmark_suite/training_data'
$build = 'Cards/artifacts/p12b-compound-move-build'
$archive = 'Cards/artifacts/fitting/contextual-schema5-g3-g6-20261213'
$state = Get-Content "$archive/state.json" -Raw | ConvertFrom-Json
$model = $state.best.model
$coverage = 'Cards/artifacts/fitting/p11-encoder-coverage/coverage-untrained.pv'
$out = 'Cards/artifacts/fitting/p12b-compound-move'
$compound = "$out/compound-untrained.pv"
$dll = "$build/Release/cards_priority.dll"
$test = "$build/Release/cards_priority_test.exe"
& $python -m pytest -q "$suite/test_compound_move_coverage.py" "$suite/test_encoder_coverage.py" "$suite/test_strict_neural.py" --basetemp=.pytest_tmp
cmake --preset msvc-x64 -B $build -DBUILD_TESTING=ON
cmake --build $build --config Release --target cards_priority cards_priority_test --parallel 4
& $test
& $python -B "$suite/benchmark_compound_move_coverage.py" --model $coverage --output $compound
& $test --check-compound-move-model $coverage $compound
& $test --check-coverage-model $model $coverage
$common = @('--library', $dll, '--model', $model, '--coverage-model', $coverage, '--compound-model', $compound, '--compound-only')
& $python -B "$suite/benchmark_strict_neural.py" @common --output "$out/smoke" --iterations 32 --pairs-per-matchup 1
& $python -B "$suite/benchmark_strict_neural.py" @common --output "$out/full" --iterations 128 --pairs-per-matchup 2 --require-compound-clean
```

The fixture checks exact ordinary-state parity, initial and partial discard,
forced sacrifice, suspended Bad Deal discard, finite policy and empty-menu
value predictions, and opponent-value invariance for two private staged choices.
The benchmark uses the P1.2 schedule and reruns the new permissive/strict pair
only (80 match attempts at the full settings). Omit `--compound-only` to rerun
all three model lanes (240 attempts). `--require-compound-clean` fails after
writing the report if any rejection remains; this is intentional.

Inspect `summary.json` and `compound.jsonl`. Success requires no committed
fallback, no mismatch, and ideally 40 identical clean pairs. A new failure
reason is a diagnostic result, not a reason to synthesize a replacement score.
An independent seed is optional after the original schedule succeeds.

For subsequent collection, both model and encoder must opt into
`--skip-untap-features --compound-move-features`; `--strict-neural` in
`train_native.py collect` still restricts collection to bounded Schema 5 self-play.
`learn_native.py` propagates the feature flag but does not yet enable strict
collection for the automatic generation cycle. Old datasets are not migrated.
