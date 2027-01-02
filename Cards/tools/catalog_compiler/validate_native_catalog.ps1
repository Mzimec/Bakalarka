# Run from the main checkout. Never changes the live generated directory.
param([string]$RunName = ("c65-" + (Get-Date -Format "yyyyMMdd-HHmmss")), [switch]$BuildSelected)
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
    $LegacyDefinitions = & python -B -c "import sys; sys.path.insert(0, 'Cards/tools'); from catalog_compiler.paths import legacy_definitions_path; print(legacy_definitions_path('Cards/tools'))"
    if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the legacy definition batch.' }
    $Results.legacy_definition_path = $LegacyDefinitions
    Run-Step 'compiler-tests' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_stage_native*.py','-v')
    $Legacy = Join-Path $Run 'legacy'
    Run-Step 'legacy-roundtrip' 'python' @('-B','Cards/tools/legacy_catalog.py','--definitions',$LegacyDefinitions,'--output',$Legacy)
    $Results.legacy = Get-Content (Join-Path $Legacy 'summary.json') -Raw | ConvertFrom-Json
    Save-Summary
    $Audit = Join-Path $Run 'all-card-audit'
    Run-Step 'all-card-audit' 'python' @('-B','Cards/tools/audit_native_catalog.py','--output',$Audit)
    $AuditSummary = Get-Content (Join-Path $Audit 'summary.json') -Raw | ConvertFrom-Json
    $Results.corpus_audit = [ordered]@{
        record_count = $AuditSummary.record_count
        strict_outcomes = $AuditSummary.strict_outcomes
        primary_blockers = $AuditSummary.primary_blockers
        identity_outcomes = $AuditSummary.identity_outcomes
        summary = 'all-card-audit/summary.json'
        records = 'all-card-audit/records.json'
        missing_decodings = 'all-card-audit/missing_decodings.json'
        missing_decodings_csv = 'all-card-audit/missing_decodings.csv'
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
    Run-Step 'merge-screened' 'python' (@('-B','Cards/tools/stage_native_catalog.py','--output',$Merged,'--prior-order','Cards/tools/catalog_batches/selected_id_order.json') + $Definitions)
    $Results.membership = Get-Content (Join-Path $Merged 'summary.json') -Raw | ConvertFrom-Json
    if ($Results.membership.missing_prior_ids.Count -gt 0) { throw 'Previously staged identities are now missing; review the set screens.' }
    $Stage = Join-Path $Run 'selected'
    Run-Step 'catalog-stage' 'python' @('-B','Cards/tools/stage_native_catalog.py','--output',$Stage,'--definitions',(Join-Path $Merged 'selected_definitions.json'))
    $Results.catalog = Get-Content (Join-Path $Stage 'summary.json') -Raw | ConvertFrom-Json
    # Disposable 1024-definition capacity fixture (including previous probes).
    # $Stage alone remains the real installation candidate.
    $Fixture = Join-Path $Run 'fixture'
    Run-Step 'fixture-stage' 'python' @('-B','Cards/tools/stage_catalog_capacity.py','--target-count','1024','--output',$Fixture,'--definitions',(Join-Path $Merged 'selected_definitions.json'),'--definitions','Cards/tools/catalog_compiler/probe/player_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/event_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/predicate_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/target_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/library_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/static_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/keyword_static_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c52_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c53_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c54_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c55_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c56_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c57_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c58_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c59_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c60_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c61_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c62_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c63_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c64_primitives.json','--definitions','Cards/tools/catalog_compiler/probe/c65_primitives.json')
    $Results.fixture_catalog = Get-Content (Join-Path $Fixture 'summary.json') -Raw | ConvertFrom-Json
    $Scratch = Join-Path $Run 'native'
    Copy-Item Cards/native -Destination $Scratch -Recurse
    Copy-Item (Join-Path $Fixture 'generated/*.inc') (Join-Path $Scratch 'generated') -Force
    Copy-Item Cards/tools/catalog_compiler/probe/native_mana_probe.cpp (Join-Path $Scratch 'checks/native_mana_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_program_probe.cpp (Join-Path $Scratch 'checks/native_program_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_keyword_probe.cpp (Join-Path $Scratch 'checks/native_keyword_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_c42_probe.cpp (Join-Path $Scratch 'checks/native_c42_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_token_probe.cpp (Join-Path $Scratch 'checks/native_token_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_player_probe.cpp (Join-Path $Scratch 'checks/native_player_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_event_probe.cpp (Join-Path $Scratch 'checks/native_event_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_predicate_probe.cpp (Join-Path $Scratch 'checks/native_predicate_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_target_probe.cpp (Join-Path $Scratch 'checks/native_target_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_library_probe.cpp (Join-Path $Scratch 'checks/native_library_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_static_probe.cpp (Join-Path $Scratch 'checks/native_static_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_capacity_probe.cpp (Join-Path $Scratch 'checks/native_capacity_probe.cpp')
    Copy-Item Cards/tools/catalog_compiler/probe/native_c54_probe.cpp (Join-Path $Scratch 'checks/native_c54_probe.cpp')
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
    add_executable(cards_catalog_c42_probe checks/native_c42_probe.cpp)
    target_include_directories(cards_catalog_c42_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_c42_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_c42_probe COMMAND cards_catalog_c42_probe)
    add_executable(cards_catalog_token_probe checks/native_token_probe.cpp)
    target_include_directories(cards_catalog_token_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_token_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_token_probe COMMAND cards_catalog_token_probe)
    add_executable(cards_catalog_player_probe checks/native_player_probe.cpp)
    target_include_directories(cards_catalog_player_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_player_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_player_probe COMMAND cards_catalog_player_probe)
    add_executable(cards_catalog_event_probe checks/native_event_probe.cpp)
    target_include_directories(cards_catalog_event_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_event_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_event_probe COMMAND cards_catalog_event_probe)
    add_executable(cards_catalog_predicate_probe checks/native_predicate_probe.cpp)
    target_include_directories(cards_catalog_predicate_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_predicate_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_predicate_probe COMMAND cards_catalog_predicate_probe)
    add_executable(cards_catalog_target_probe checks/native_target_probe.cpp)
    target_include_directories(cards_catalog_target_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_target_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_target_probe COMMAND cards_catalog_target_probe)
    add_executable(cards_catalog_library_probe checks/native_library_probe.cpp)
    target_include_directories(cards_catalog_library_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_library_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_library_probe COMMAND cards_catalog_library_probe)
    add_executable(cards_catalog_static_probe checks/native_static_probe.cpp)
    target_include_directories(cards_catalog_static_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_static_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_static_probe COMMAND cards_catalog_static_probe)
    add_executable(cards_catalog_c54_probe checks/native_c54_probe.cpp)
    target_include_directories(cards_catalog_c54_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_c54_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_c54_probe COMMAND cards_catalog_c54_probe)
    add_executable(cards_catalog_capacity_probe checks/native_capacity_probe.cpp)
    target_include_directories(cards_catalog_capacity_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_catalog_capacity_probe PRIVATE cards_priority)
    add_test(NAME cards_catalog_capacity_probe COMMAND cards_catalog_capacity_probe)
endif()
'@
    $Build = Join-Path $Run 'build'
    Run-Step 'configure' 'cmake' @('-S',$Scratch,'-B',$Build,'-DBUILD_TESTING=ON')
    Run-Step 'build' 'cmake' @('--build',$Build,'--config','Release')
    Run-Step 'ctest' 'ctest' @('--test-dir',$Build,'-C','Release','--output-on-failure')
    Run-Step 'mana-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_mana_probe$','-V')
    Run-Step 'program-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_program_probe$','-V')
    Run-Step 'keyword-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_keyword_probe$','-V')
    Run-Step 'c42-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_c42_probe$','-V')
    Run-Step 'token-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_token_probe$','-V')
    Run-Step 'player-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_player_probe$','-V')
    Run-Step 'event-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_event_probe$','-V')
    Run-Step 'predicate-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_predicate_probe$','-V')
    Run-Step 'target-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_target_probe$','-V')
    Run-Step 'library-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_library_probe$','-V')
    Run-Step 'static-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_static_probe$','-V')
    Run-Step 'capacity-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_capacity_probe$','-V')
    Run-Step 'c54-probe' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_catalog_c54_probe$','-V')
    if ($BuildSelected) {
        # Build the actual selected catalog separately, never the capacity
        # fixture. No generated tables in the working tree are overwritten.
        $SelectedNative = Join-Path $Run 'selected-native'
        $SelectedBuild = Join-Path $Run 'selected-build'
        Copy-Item Cards/native -Destination $SelectedNative -Recurse
        Copy-Item (Join-Path $Stage 'generated/*.inc') (Join-Path $SelectedNative 'generated') -Force
        Copy-Item Cards/tools/catalog_compiler/probe/native_selected_probe.cpp (Join-Path $SelectedNative 'checks/native_selected_probe.cpp')
        Add-Content -Encoding ASCII (Join-Path $SelectedNative 'CMakeLists.txt') @'
if(BUILD_TESTING)
    add_executable(cards_selected_catalog_probe checks/native_selected_probe.cpp)
    target_include_directories(cards_selected_catalog_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cards_selected_catalog_probe PRIVATE cards_priority)
    add_test(NAME cards_selected_catalog_probe COMMAND cards_selected_catalog_probe)
endif()
'@
        Run-Step 'selected-configure' 'cmake' @('-S',$SelectedNative,'-B',$SelectedBuild,'-DBUILD_TESTING=ON')
        Run-Step 'selected-build' 'cmake' @('--build',$SelectedBuild,'--config','Release')
        Run-Step 'selected-ctest' 'ctest' @('--test-dir',$SelectedBuild,'-C','Release','--output-on-failure')
        Run-Step 'selected-menu-probe' 'ctest' @('--test-dir',$SelectedBuild,'-C','Release','-R','^cards_selected_catalog_probe$','-V')
        $Results.selected_build = 'passed'
        $Results.selected_build_directory = 'selected-build'
        $Results.known_legacy_semantic_gap_ids = @(95,96,97,98,101,104,112,113)
        $Results.selected_neural_certification = 'menu_smoke_only; legacy gaps reported in selected-menu-probe.log'
    }
    $Results.status = 'passed'
    $Results.runtime_semantics = 'native_regression_suite_and_mana_program_keyword_c42_token_player_event_predicate_target_library_static_capacity_c52_c53_c54_c55_c56_c57_c58_c59_c60_c61_c62_behavior_probes_passed; other_selected_card_behavior_not_individually_validated'
    $Results.installation = 'staged_only; review authored definitions before copying all five tables from selected, never fixture'
    Save-Summary
    Write-Host "Review $Run/summary.json and each selected_definitions.json. No live catalog modified."
} catch {
    $Results.status = 'failed'
    $Results.error = $_.Exception.Message
    Save-Summary
    throw
}
