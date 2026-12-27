# Run from the main checkout. Never changes the live generated directory.
param([string]$RunName = ("c36-" + (Get-Date -Format "yyyyMMdd-HHmmss")))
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
    $Definitions = @()
    foreach ($Set in @('fdn','blb','tdm')) {
        $Source = "Cards/tools/catalog_batches/set_catalogs/$Set.json"
        $Out = Join-Path $Run $Set
        Run-Step "$Set-screen" 'python' @('-B','Cards/tools/stage_native_catalog.py','--screen-set',$Source,'--output',$Out)
        $Screen = Get-Content (Join-Path $Out 'summary.json') -Raw | ConvertFrom-Json
        $Results.sets[$Set] = $Screen.counts
        $Selected = Join-Path $Out 'selected_definitions.json'
        if (Test-Path $Selected) { $Definitions += @('--definitions',$Selected) }
    }
    if ($Definitions.Count -eq 0) { throw "No new supported definitions selected." }
    $Stage = Join-Path $Run 'selected'
    Run-Step 'catalog-stage' 'python' (@('-B','Cards/tools/stage_native_catalog.py','--output',$Stage) + $Definitions)
    $Results.catalog = Get-Content (Join-Path $Stage 'summary.json') -Raw | ConvertFrom-Json
    $Scratch = Join-Path $Run 'native'
    Copy-Item Cards/native -Destination $Scratch -Recurse
    Copy-Item (Join-Path $Stage 'generated/*.inc') (Join-Path $Scratch 'generated') -Force
    $Build = Join-Path $Run 'build'
    Run-Step 'configure' 'cmake' @('-S',$Scratch,'-B',$Build,'-DBUILD_TESTING=ON')
    Run-Step 'build' 'cmake' @('--build',$Build,'--config','Release')
    Run-Step 'ctest' 'ctest' @('--test-dir',$Build,'-C','Release','--output-on-failure')
    $Results.status = 'passed'
    $Results.runtime_semantics = 'existing_native_regression_suite_passed; selected_card_specific_behavior_not_validated'
    $Results.installation = 'staged_only; review authored definitions before copying all five tables'
    Save-Summary
    Write-Host "Review $Run/summary.json and each selected_definitions.json. No live catalog modified."
} catch {
    $Results.status = 'failed'
    $Results.error = $_.Exception.Message
    Save-Summary
    throw
}
