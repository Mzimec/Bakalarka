# Stage and compare complete reference/semantic catalogs, without installing.
param([string]$RunName = ("r1j-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
      [string]$Definitions = '', [switch]$EventProbes, [switch]$RuntimeOnly,
      [switch]$BuildPlayable, [switch]$ActivateRuntime)
$ErrorActionPreference = 'Stop'
if ($BuildPlayable -and -not $RuntimeOnly) { throw 'BuildPlayable requires RuntimeOnly.' }
if ($ActivateRuntime -and (-not $RuntimeOnly -or -not $BuildPlayable -or -not $EventProbes -or $Definitions)) {
    throw 'ActivateRuntime requires RuntimeOnly, BuildPlayable, EventProbes and the complete default corpus.'
}
if (-not (Test-Path "Cards/tools/stage_r1_catalog.py")) { throw "Run from the native repository root." }
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw "Invalid run name." }
$Run = Join-Path (Get-Location) "Cards/artifacts/$RunName"
if (Test-Path $Run) { throw "Choose a fresh run name." }
New-Item -ItemType Directory -Path $Run | Out-Null
function Step([string]$Name,[string]$File,[string[]]$Arguments) {
    $Log = Join-Path $Run "$Name.log"
    Write-Host "Running $Name (log: $Log)"
    $Previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $File @Arguments *> $Log
        $Code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $Previous }
    if ($Code -ne 0) { Get-Content $Log -Tail 40 | Out-Host; throw "$Name failed: $Code" }
}
Step 'linker-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1_catalog.py','-v')
Step 'event-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1j_events.py','-v')
Step 'semantic-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_rules_ir.py','-v')
Step 'result-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1t_results.py','-v')
Step 'selector-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1u_targets.py','-v')
Step 'binding-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1v_bindings.py','-v')
Step 'runtime-admission-unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_r1s_runtime_admission.py','-v')
$RuntimeArgs = @()
if ($RuntimeOnly) { $RuntimeArgs = @('--runtime-only') }
if (-not $Definitions) {
    if ($RuntimeOnly) {
        $MergeArgs = @()
        foreach ($Set in @('fdn','blb','tdm')) {
            $Source = "Cards/tools/catalog_batches/set_catalogs/$Set.json"
            $Selected = "$Run/$Set"
            Step "$Set-runtime-screen" 'python' @('-B','Cards/tools/stage_native_catalog.py',
                '--runtime-only','--screen-set',$Source,'--output',$Selected)
            $MergeArgs += @('--merge-screened',"$Selected/selected_definitions.json")
        }
        Step 'runtime-merge' 'python' (@('-B','Cards/tools/stage_native_catalog.py','--runtime-only',
            '--prior-order','Cards/tools/catalog_batches/selected_id_order.json','--output',"$Run/merged") + $MergeArgs)
        $Definitions = "$Run/merged/selected_definitions.json"
    } else {
        Step 'c65-regression' 'powershell.exe' @('-NoProfile','-ExecutionPolicy','Bypass','-File',
            'Cards/tools/catalog_compiler/validate_native_catalog.ps1','-RunName',"$RunName-c65",'-BuildSelected')
        $Definitions = "Cards/artifacts/$RunName-c65/merged/selected_definitions.json"
    }
}
if (-not (Test-Path $Definitions -PathType Leaf)) { throw "Missing selected definitions: $Definitions" }
Step 'stage' 'python' (@('-B','Cards/tools/stage_r1_catalog.py','--definitions',$Definitions,'--output',"$Run/staged") + $RuntimeArgs)
$ProbeStage = "$Run/staged"
if ($EventProbes) {
    $ProbeStage = "$Run/staged-test"
    $FixtureArgs = @()
    if ($RuntimeOnly) { $FixtureArgs = @('--definitions','Cards/tools/rules_ir/fixtures/r1s_runtime.json','--definitions','Cards/tools/rules_ir/fixtures/r1t_results.json') }
    Step 'stage-event-fixtures' 'python' (@('-B','Cards/tools/stage_r1_catalog.py',
        '--definitions',$Definitions,'--definitions','Cards/tools/rules_ir/fixtures/r1j_events.json',
        '--output',$ProbeStage) + $RuntimeArgs + $FixtureArgs)
}
$Scratch = Join-Path $Run 'native'
Copy-Item Cards/native -Destination $Scratch -Recurse
Copy-Item (Join-Path $ProbeStage 'generated/*.inc') (Join-Path $Scratch 'generated') -Force
Copy-Item Cards/tools/rules_ir/fixtures/native_linked_probe.cpp (Join-Path $Scratch 'checks/native_linked_probe.cpp')
if ($EventProbes) {
    Copy-Item Cards/tools/rules_ir/fixtures/native_r1j_event_probe.cpp (Join-Path $Scratch 'checks/native_r1j_event_probe.cpp')
}
foreach ($Variant in @('reference','linked')) {
    $Build = Join-Path $Run "$Variant-build"
    $Flag = if ($Variant -eq 'linked') { 'ON' } else { 'OFF' }
    Step "$Variant-configure" 'cmake' @('-S',$Scratch,'-B',$Build,'-DBUILD_TESTING=ON',
        '-DCARDS_R1_LINKED_PROBE=ON',"-DCARDS_R1_LINKED_CATALOG=$Flag")
    Step "$Variant-build" 'cmake' @('--build',$Build,'--config','Release','--target','cards_r1_linked_probe')
    if ($EventProbes) {
        Step "$Variant-event-build" 'cmake' @('--build',$Build,'--config','Release','--target','cards_r1j_event_probe')
        Step "$Variant-event-test" 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_r1j_event_probe$','--output-on-failure')
    }
    $Exe = Join-Path $Build 'Release/cards_r1_linked_probe.exe'
    if (-not (Test-Path $Exe)) { $Exe = Join-Path $Build 'cards_r1_linked_probe.exe' }
    if (-not (Test-Path $Exe)) { throw "Probe executable not found: $Exe" }
    $Process = Start-Process -FilePath $Exe -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $Run "$Variant.csv") -RedirectStandardError (Join-Path $Run "$Variant-probe.log")
    if ($Process.ExitCode -ne 0) { throw "$Variant probe failed with exit code $($Process.ExitCode)" }
}
Step 'differential' 'python' @('-B','Cards/tools/compare_r1_catalog.py',
    '--reference',"$Run/reference.csv",'--linked',"$Run/linked.csv",
    '--reference-log',"$Run/reference-probe.log",'--linked-log',"$Run/linked-probe.log",
    '--stage',"$ProbeStage/summary.json",'--output',"$Run/differential.json")
Step 'corpus-audit' 'python' (@('-B','Cards/tools/audit_native_catalog.py','--output',"$Run/corpus-audit") + $RuntimeArgs)
$PlayableExe = $null
if ($BuildPlayable) {
    # Never use the fixture-extended catalog for an actual game.
    $PlayableSource = Join-Path $Run 'playable-native'
    $PlayableBuild = Join-Path $Run 'playable-build'
    Copy-Item Cards/native -Destination $PlayableSource -Recurse
    Copy-Item (Join-Path $Run 'staged/generated/*.inc') (Join-Path $PlayableSource 'generated') -Force
    Step 'playable-configure' 'cmake' @('-S',$PlayableSource,'-B',$PlayableBuild,
        '-DBUILD_TESTING=OFF','-DCARDS_R1_LINKED_CATALOG=ON')
    Step 'playable-build' 'cmake' @('--build',$PlayableBuild,'--config','Release','--target','cards_native')
    $PlayableExe = Join-Path $PlayableBuild 'Release/cards_native.exe'
    if (-not (Test-Path $PlayableExe)) { $PlayableExe = Join-Path $PlayableBuild 'cards_native.exe' }
    if (-not (Test-Path $PlayableExe)) { throw "Playable native executable not found: $PlayableExe" }
    Write-Host "Runtime-only console executable: $PlayableExe"
    if ($ActivateRuntime) {
        # An actual fixture-free match containing newly admitted cards, not the legacy demo.
        $DeckA = Join-Path $Run 'runtime-smoke-a.txt'
        $DeckB = Join-Path $Run 'runtime-smoke-b.txt'
        @('4 Fabled Passage','4 Trade Route Envoy','52 Forest') | Set-Content -Encoding ASCII $DeckA
        @('4 Shock','4 Nest Robber','52 Mountain') | Set-Content -Encoding ASCII $DeckB
        Step 'playable-smoke' $PlayableExe @('--auto','--decks',$DeckA,$DeckB,'--seed','41',
            '--search','modular','--worlds','0','--max-turns','100','--max-decisions','10000')
    }
}
$Stage = Get-Content "$Run/staged/summary.json" -Raw | ConvertFrom-Json
$Diff = Get-Content "$Run/differential.json" -Raw | ConvertFrom-Json
$Corpus = Get-Content "$Run/corpus-audit/summary.json" -Raw | ConvertFrom-Json
$Blocked = $Corpus.strict_outcomes.decode_blocked + $Corpus.strict_outcomes.rules_blocked + $Corpus.strict_outcomes.neural_classification_blocked + $Corpus.strict_outcomes.semantic_translation_blocked
@{status='passed'; schema_version=10; runtime_only=$RuntimeOnly.IsPresent; staged_count=$Stage.staged_count;
  deck_eligible_count=$Stage.deck_eligible_count; token_count=$Stage.token_count;
  linked_bodies=$Stage.linked_bodies; blocked_bodies=$Stage.blocked_bodies;
  differential=$Diff; event_probes=$EventProbes.IsPresent; corpus_blocked=$Blocked; corpus_blocker_types=$Corpus.primary_blockers.Count;
  installable=$false; neural_ready=$false; playable_executable=$PlayableExe} | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 (Join-Path $Run 'summary.json')
Write-Host "Staged $($Stage.staged_count) definitions, $($Stage.linked_bodies) bodies; $($Diff.matching_success) matching scenarios."
Write-Host "Draft records blocked: $Blocked; primary blocker types: $($Corpus.primary_blockers.Count)"
$Corpus.primary_blockers | Select-Object -First 20 | Format-Table -AutoSize | Out-Host
if ($ActivateRuntime) {
    # Keep the original generated directory as the compiler baseline. Change
    # the active runtime pointer only after all checks and the match pass.
    if ($Stage.blocked_bodies -ne 0 -or $Diff.status -ne 'passed' -or -not $Stage.runtime_only) {
        throw 'Runtime promotion gates failed.'
    }
    $Active = Join-Path (Get-Location) 'Cards/artifacts/active-runtime.json'
    $Temporary = "$Active.$RunName.tmp"
    @{
        schema_version=10; mode='runtime_only'; neural_ready=$false;
        deck_eligible_count=$Stage.deck_eligible_count; token_count=$Stage.token_count;
        executable=$PlayableExe; executable_sha256=(Get-FileHash $PlayableExe -Algorithm SHA256).Hash;
        stage_summary=(Join-Path $Run 'staged/summary.json'); validation_summary=(Join-Path $Run 'summary.json');
        selected_definitions=$Definitions; smoke_log=(Join-Path $Run 'playable-smoke.log')
    } | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 $Temporary
    if (Test-Path -LiteralPath $Active) { [System.IO.File]::Replace($Temporary,$Active,"$Active.$RunName.previous") }
    else { [System.IO.File]::Move($Temporary,$Active) }
    Write-Host "Active runtime catalog: $Active"
} else { Write-Host "R1 linked catalog passed: $Run. Nothing activated." }
if ($RuntimeOnly) { Write-Host 'Runtime-only catalog: neural model loading and feature extraction disabled.' }
