# Native R1 test-only fixture. Does not alter the installed generated tables.
param([string]$RunName = ("r1-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
      [switch]$FullRegression)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path "Cards/tools/compile_rules_ir.py")) { throw "Run from the native repository root." }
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
Step 'unit' 'python' @('-B','-m','unittest','discover','-s','Cards/tools','-p','test_rules_ir.py','-v')
Step 'module' 'python' @('-B','Cards/tools/compile_rules_ir.py','--definitions','Cards/tools/rules_ir/fixtures/abilities.json','--output',"$Run/module")
Step 'fixture' 'python' @('-B','Cards/tools/stage_r1_fixture.py','--output',"$Run/fixture")
$Scratch = Join-Path $Run 'native'
Copy-Item Cards/native -Destination $Scratch -Recurse
Copy-Item (Join-Path $Run 'fixture/generated/*.inc') (Join-Path $Scratch 'generated') -Force
Copy-Item Cards/tools/rules_ir/fixtures/native_r1_probe.cpp (Join-Path $Scratch 'checks/native_r1_probe.cpp')
$Build = Join-Path $Run 'build'
Step 'configure' 'cmake' @('-S',$Scratch,'-B',$Build,'-DBUILD_TESTING=ON','-DCARDS_R1_FIXTURE=ON')
Step 'build' 'cmake' @('--build',$Build,'--config','Release','--target','cards_r1_probe')
Step 'test' 'ctest' @('--test-dir',$Build,'-C','Release','-R','^cards_r1_probe$','--output-on-failure')
if ($FullRegression) {
    Step 'full-regression' 'powershell.exe' @('-NoProfile','-ExecutionPolicy','Bypass','-File',
        'Cards/tools/catalog_compiler/validate_native_catalog.ps1','-RunName',"$RunName-c65-regression",'-BuildSelected')
    $Regression = Join-Path (Get-Location) "Cards/artifacts/$RunName-c65-regression"
    Step 'migration-audit' 'python' @('-B','Cards/tools/audit_r1_migration.py',
        '--definitions','Cards/tools/catalog_batches/set_catalogs/legacy.json',
        '--definitions',(Join-Path $Regression 'merged/selected_definitions.json'),
        '--output',"$Run/migration")
    Step 'migration-module' 'python' @('-B','Cards/tools/compile_rules_ir.py',
        '--native',(Join-Path $Regression 'native'),
        '--definitions',"$Run/migration/translated_abilities.json",'--output',"$Run/migrated-module")
    $Audit = Get-Content "$Run/migration/summary.json" -Raw | ConvertFrom-Json
    Write-Host "Semantic bodies: $($Audit.translated)/$($Audit.program_bodies), blocked $($Audit.blocked), types $($Audit.blocker_type_count)"
    $Audit.primary_reasons | Format-List | Out-Host
    Step 'corpus-audit' 'python' @('-B','Cards/tools/audit_native_catalog.py','--output',"$Run/corpus-audit")
    $Corpus = Get-Content "$Run/corpus-audit/summary.json" -Raw | ConvertFrom-Json
    $Blocked = $Corpus.strict_outcomes.decode_blocked + $Corpus.strict_outcomes.rules_blocked + $Corpus.strict_outcomes.neural_classification_blocked
    Write-Host "Draft records: $($Corpus.record_count), classified $($Corpus.strict_outcomes.classification_passed), blocked $Blocked, types $($Corpus.primary_blockers.Count)"
    $Corpus.primary_blockers | Select-Object -First 20 | Format-Table -AutoSize | Out-Host
    Write-Host "Complete blockers: $Run/corpus-audit/missing_decodings.csv"

}
@{status='passed'; schema_version=10; fixture_runtime='passed'; installable=$false; neural_ready=$false;
  full_regression=[bool]$FullRegression} | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Run 'summary.json')
Write-Host "R1 fixture passed: $Run. Nothing installed."
