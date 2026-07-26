param(
    [string]$ProjectRoot = "C:\dev\pepe-quant-lab-v080",
    [string]$LabRoot = "",
    [string]$HistoryRoot = "",
    [string]$OutputRoot = "",
    [int]$Seed = 42,
    [switch]$AllowConflictingDuplicates,
    [switch]$SkipDependencyInstall
)

$ErrorActionPreference = "Stop"
Set-Location $ProjectRoot

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found: $ProjectRoot\.venv"
}

$module = Join-Path $ProjectRoot "src\pepe_quant\research\portfolio_validation_v011.py"
if (-not (Test-Path $module)) {
    throw "v0.11 module not found: $module"
}

Write-Host "Checking v0.11 runtime dependencies..." -ForegroundColor DarkCyan
& $python -c "import numpy, pandas, pyarrow"
if ($LASTEXITCODE -ne 0) {
    if ($SkipDependencyInstall) {
        throw "Missing Python dependencies. Run install_v011_patch.ps1 or remove -SkipDependencyInstall."
    }
    Write-Host "Installing numpy, pandas and pyarrow into .venv..." -ForegroundColor Yellow
    & $python -m pip install --disable-pip-version-check "numpy>=1.26,<3" "pandas>=2.2,<3" "pyarrow>=15,<22"
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed"
    }
    & $python -c "import numpy, pandas, pyarrow; print('Dependencies OK')"
    if ($LASTEXITCODE -ne 0) {
        throw "Dependencies are still unavailable after installation"
    }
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

Write-Host "PEPE Quant Lab v0.11.1 Portfolio Validation" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"
Write-Host "Source lab: $LabRoot"
Write-Host "History: $HistoryRoot"
Write-Host "Output: $OutputRoot"

& $python @argsList
if ($LASTEXITCODE -ne 0) {
    throw "portfolio-validation-v011 failed with exit code $LASTEXITCODE"
}

Write-Host "Done. Results: $OutputRoot" -ForegroundColor Green
