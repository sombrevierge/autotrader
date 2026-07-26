param(
    [string]$ProjectRoot = "C:\dev\pepe-quant-lab-v080"
)

$ErrorActionPreference = "Stop"
$PatchRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

$files = @(
    @{ Source = "src\pepe_quant\research\portfolio_validation_v011.py"; Target = "src\pepe_quant\research\portfolio_validation_v011.py" },
    @{ Source = "scripts\run_portfolio_validation_v011.ps1"; Target = "scripts\run_portfolio_validation_v011.ps1" },
    @{ Source = "docs\PORTFOLIO_VALIDATION_V011.md"; Target = "docs\PORTFOLIO_VALIDATION_V011.md" },
    @{ Source = "tests\test_portfolio_validation_v011.py"; Target = "tests\test_portfolio_validation_v011.py" }
)

foreach ($item in $files) {
    $source = Join-Path $PatchRoot $item.Source
    $target = Join-Path $ProjectRoot $item.Target
    if (-not (Test-Path $source)) {
        throw "Patch file is missing: $source"
    }
    $targetDir = Split-Path -Parent $target
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    Copy-Item -Path $source -Destination $target -Force
    Write-Host "Installed $($item.Target)"
}

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $python) {
    & $python -m compileall (Join-Path $ProjectRoot "src\pepe_quant\research\portfolio_validation_v011.py")
    if ($LASTEXITCODE -ne 0) {
        throw "compileall failed"
    }
    & $python -m pytest (Join-Path $ProjectRoot "tests\test_portfolio_validation_v011.py") -q
    if ($LASTEXITCODE -ne 0) {
        throw "v0.11 tests failed"
    }
} else {
    Write-Warning "Virtual environment was not found. Files were installed, but tests were not run."
}

Write-Host "PEPE Quant Lab v0.11 patch installed into $ProjectRoot" -ForegroundColor Green
