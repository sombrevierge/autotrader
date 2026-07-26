param(
    [string]$ProjectRoot = "C:\dev\pepe-quant-lab-v080",
    [string]$LabRoot = "",
    [string]$HistoryRoot = "",
    [string]$OutputRoot = "",
    [int]$Seed = 42,
    [switch]$AllowConflictingDuplicates
)

$ErrorActionPreference = "Stop"
Set-Location $ProjectRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Virtual environment not found: $ProjectRoot\.venv"
}

$python = ".\.venv\Scripts\python.exe"
$module = Join-Path $ProjectRoot "src\pepe_quant\research\portfolio_validation_v011.py"
if (-not (Test-Path $module)) {
    throw "v0.11 module not found: $module"
}

if ([string]::IsNullOrWhiteSpace($LabRoot)) {
    $LabRoot = Join-Path $ProjectRoot "lab-data\labs\multiscale-cloud-common-v010"
}
if ([string]::IsNullOrWhiteSpace($HistoryRoot)) {
    $HistoryRoot = Join-Path $ProjectRoot "lab-data\historical"
}
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $ProjectRoot "lab-data\labs\portfolio-validation-v011"
}

$argsList = @(
    $module,
    "--project-root", $ProjectRoot,
    "--lab-root", $LabRoot,
    "--history-root", $HistoryRoot,
    "--output-root", $OutputRoot,
    "--seed", $Seed
)
if ($AllowConflictingDuplicates) {
    $argsList += "--allow-conflicting-duplicates"
}

Write-Host "PEPE Quant Lab v0.11 Portfolio Validation" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"
Write-Host "Source lab: $LabRoot"
Write-Host "History: $HistoryRoot"
Write-Host "Output: $OutputRoot"

& $python @argsList
if ($LASTEXITCODE -ne 0) {
    throw "portfolio-validation-v011 failed with exit code $LASTEXITCODE"
}

Write-Host "Done. Results: $OutputRoot" -ForegroundColor Green
