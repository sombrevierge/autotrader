param(
    [string]$ProjectRoot = "C:\dev\pepe-quant-lab-v080",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$PatchRoot = (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ProjectRoot = (Resolve-Path $ProjectRoot).Path

$files = @(
    @{ Source = "src\pepe_quant\research\portfolio_validation_v011.py"; Target = "src\pepe_quant\research\portfolio_validation_v011.py" },
    @{ Source = "src\pepe_quant\research\portfolio_validation_v0112.py"; Target = "src\pepe_quant\research\portfolio_validation_v0112.py" },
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
    $sourceFull = [System.IO.Path]::GetFullPath($source)
    $targetFull = [System.IO.Path]::GetFullPath($target)
    $targetDir = Split-Path -Parent $targetFull
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    if ([string]::Equals($sourceFull, $targetFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        Write-Host "Already installed $($item.Target)"
    } else {
        Copy-Item -Path $sourceFull -Destination $targetFull -Force
        Write-Host "Installed $($item.Target)"
    }
}

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment was not found: $python"
}

Write-Host "Checking v0.11.2 runtime dependencies..." -ForegroundColor Cyan
& $python -c "import numpy, pandas, pyarrow"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing missing dependencies into the project virtual environment..." -ForegroundColor Yellow
    & $python -m pip install --disable-pip-version-check "numpy>=1.26,<3" "pandas>=2.2,<3" "pyarrow>=15,<22"
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed"
    }
}

& $python -m compileall `
    (Join-Path $ProjectRoot "src\pepe_quant\research\portfolio_validation_v011.py") `
    (Join-Path $ProjectRoot "src\pepe_quant\research\portfolio_validation_v0112.py")
if ($LASTEXITCODE -ne 0) {
    throw "compileall failed"
}

if (-not $SkipTests) {
    & $python -m pytest (Join-Path $ProjectRoot "tests\test_portfolio_validation_v011.py") -q
    if ($LASTEXITCODE -ne 0) {
        throw "v0.11 tests failed"
    }
}

Write-Host "PEPE Quant Lab v0.11.2 patch is ready in $ProjectRoot" -ForegroundColor Green
