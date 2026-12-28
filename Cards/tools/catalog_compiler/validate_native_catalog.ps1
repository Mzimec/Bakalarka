# Run from the main checkout. Never changes the live generated directory.
param([string]$RunName = ("c41-" + (Get-Date -Format "yyyyMMdd-HHmmss")))
$ErrorActionPreference = 'Stop'
if (-not (Test-Path "Cards/tools/stage_native_catalog.py")) {
    throw "Run from the root of the native main checkout."
}
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw "Invalid RunName." }
$Run = Join-Path (Get-Location) "Cards/artifacts/$RunName"
if (Test-Path $Run) { throw "Choose a fresh RunName: $Run already exists." }
New-Item -ItemType Directory -Path $Run | Out-Null
$Results = [ordered]@{
    status = 'running'
    schema_version = 9
    reference_gameplay_imported = $false
    runtime_semantics = 'not_validated'
    steps = [ordered]@{}
    sets = [ordered]@{}
}
function Save-Summary {
    $Results | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 (Join-Path $Run 'summary.json')
}
function Run-Step([string]$Name, [string]$File, [string[]]$Arguments) {
    $Log = Join-Path $Run "$Name.log"
    Write-Host "Running $Name (log: $Log)"
    # Windows PowerShell 5 treats redirected native stderr as ErrorRecords.
    # Record the exit code rather than mistaking normal unittest output for failure.
    $Previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $File @Arguments *> $Log
        $Code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $Previous }
    $Results.steps[$Name] = @{ exit_code = $Code; log = "$Name.log" }
    Save-Summary
    if ($Code -ne 0) {
        Get-Content $Log -Tail 35 | Out-Host
        throw "$Name failed with exit code $Code"
    }
}
try {
    Run-Step 'compiler-tests' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_stage_native*.py','-v')
    $Legacy = Join-Path $Run 'legacy'
    Run-Step 'legacy-roundtrip' 'python' @('-B','Cards/tools/legacy_catalog.py','--definitions','Cards/tools/catalog_batches/legacy.json','--output',$Legacy)
    $Results.legacy = Get-Content (Join-Path $Legacy 'summary.json') -Raw | ConvertFrom-Json
    Save-Summary
    $Audit = Join-Path $Run 'all-card-audit'
    Run-Step 'all-card-audit' 'python' @('-B','Cards/tools/audit_native_catalog.py','--output',$Audit)
    $AuditSummary = Get-Content (Join-Path $Audit 'summary.json') -Raw | ConvertFrom-Json
    $Results.corpus_audit = [ordered]@{
        record_count = $AuditSummary.record_count
        strict_outcomes = $AuditSummary.strict_outcomes
        identity_outcomes = $AuditSummary.identity_outcomes
        summary = 'all-card-audit/summary.json'
        records = 'all-card-audit/records.json'
    }
    Save-Summary
    $Definitions = @()
    foreach ($Set in @('fdn','blb','tdm')) {
        $Source = "Cards/tools/catalog_batches/set_catalogs/$Set.json"
        $Out = Join-Path $Run $Set
        Run-Step "$Set-screen" 'python' @('-B','Cards/tools/stage_native_catalog.py','--screen-set',$Source,'--output',$Out)
        $Screen = Get-Content (Join-Path $Out 'summary.json') -Raw | ConvertFrom-Json
        $Results.sets[$Set] = $Screen.counts
        $Selected = Join-Path $Out 'selected_definitions.json'
        if (Test-Path $Selected) { $Definitions += @('--merge-screened',$Selected) }
    }
    if ($Definitions.Count -eq 0) { throw "No new supported definitions selected." }
    $Merged = Join-Path $Run 'merged'
    Run-Step 'merge-screened' 'python' (@('-B','Cards/tools/stage_native_catalog.py','--output',$Merged) + $Definitions)
    $Results.membership = Get-Content (Join-Path $Merged 'summary.json') -Raw | ConvertFrom-Json
    $Stage = Join-Path $Run 'selected'
    Run-Step 'catalog-stage' 'python' @('-B','Cards/tools/stage_native_catalog.py','--output',$Stage,'--definitions',(Join-Path $Merged 'selected_definitions.json'))
    $Results.catalog = Get-Content (Join-Path $Stage 'summary.json') -Raw | ConvertFrom-Json
    $Scratch = Join-Path $Run 'native'
    Copy-Item Cards/native -Destination $Scratch -Recurse
    Copy-Item (Join-Path $Stage 'generated/*.inc') (Join-Path $Scratch 'generated') -Force
    Copy-Item Cards/tools/catalog_compiler/probe/native_mana_probe.cpp (Join-Path $Scratch 'checks/native_mana_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_program_probe.cpp (Join-Path $Scratch 'checks/native_program_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_keyword_probe.cpp (Join-Path $Scratch 'checks/native_keyword_probe.cpp')
    # Add the regression executable only in the scratch tree. The DLL/API
    # are unmodified; the probe exercises public native actions and undo.
    Add-Content -Encoding ASCII (Join-Path $Scratch 'CMakeLists.txt') @'
if(BUILD_TESTING)
    add_executable(cards_catalog_mana_probe checks/native_mana_probe.cpp)
    target_include_directories(cards_catalog_mana_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_mana_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_mana_probe COMMAND cards_catalog_mana_probe)
    add_executable(cards_catalog_program_probe checks/native_program_probe.cpp)
    target_include_directories(cards_catalog_program_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_program_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_program_probe COMMAND cards_catalog_program_probe)
    add_executable(cards_catalog_keyword_probe checks/native_keyword_probe.cpp)
    target_include_directories(cards_catalog_keyword_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_keyword_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_keyword_probe COMMAND cards_catalog_keyword_probe)
endif()
'@
    $Build = Join-Path $Run 'build'
    Run-Step 'configure' 'cmake' @('-S',$Scratch,'-B',$Build,'-DBUILD_TESTING=ON')
    Run-Step 'build' 'cmake' @('--build',$Build,'--config','Release')
    Run-Step 'ctest' 'ctest' @('--test-dir',$Build,'-C','Release','--output-on-failure')
    Run-Step 'mana-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_mana_probe$','-V')
    Run-Step 'program-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_program_probe$','-V')
    Run-Step 'keyword-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_keyword_probe$','-V')
    $Results.status = 'passed'
    $Results.runtime_semantics = 'native_regression_suite_and_mana_program_keyword_behavior_probes_passed; other_selected_card_behavior_not_individually_validated'
    $Results.installation = 'staged_only; review authored definitions before copying all five tables'
    Save-Summary
    Write-Host "Review $Run/summary.json and each selected_definitions.json. No live catalog modified."
} catch {
    $Results.status = 'failed'
    $Results.error = $_.Exception.Message
    Save-Summary
    throw
}
