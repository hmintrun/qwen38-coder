[CmdletBinding()]
param(
    [string]$SmokeOutDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$targetDir = if ([string]::IsNullOrWhiteSpace($SmokeOutDir)) {
    Join-Path $repoRoot "local_dry_run_out"
} else {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SmokeOutDir)
}

Push-Location $repoRoot
try {
    Write-Host "=== [1/4] Running pytest suite ==="
    & uv run --extra dev pytest -v
    if ($LASTEXITCODE -ne 0) {
        throw "pytest failed with exit code $LASTEXITCODE."
    }

    Write-Host ""
    Write-Host "=== [2/4] Checking WSL2 Colab CLI bridge (read-only) ==="
    & (Join-Path $PSScriptRoot "setup_local_bridge.ps1") -CheckOnly
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        throw "setup_local_bridge.ps1 -CheckOnly failed with exit code $LASTEXITCODE."
    }

    Write-Host ""
    Write-Host "=== [3/4] Packaging source archive & verifying Google Drive dry-run ==="
    & (Join-Path $PSScriptRoot "push_to_gdrive.ps1") -DryRun
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        throw "push_to_gdrive.ps1 -DryRun failed with exit code $LASTEXITCODE."
    }

    $trainUltraPath = Join-Path $repoRoot "src\colab_coder\train_ultra.py"
    if (Test-Path -LiteralPath $trainUltraPath) {
        Write-Host ""
        Write-Host "=== [4/4] Running train_ultra local_dry_run ==="
        if (-not (Test-Path -LiteralPath $targetDir)) {
            New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        }
        & uv run python -m colab_coder.train_ultra --mode local_dry_run --drive-root $targetDir
        if ($LASTEXITCODE -ne 0) {
            throw "colab_coder.train_ultra local_dry_run failed with exit code $LASTEXITCODE."
        }

        $summaryFiles = @(Get-ChildItem -LiteralPath $targetDir -Filter "run_summary.json" -Recurse -File -ErrorAction SilentlyContinue)
        if ($summaryFiles.Count -gt 0) {
            Write-Host "--- run_summary.json ---"
            Write-Host (Get-Content -LiteralPath $summaryFiles[0].FullName -Raw)
        } else {
            Write-Warning "train_ultra completed, but run_summary.json was not found under $targetDir."
        }
    } else {
        Write-Host ""
        Write-Host "=== [4/4] Skipping train_ultra local_dry_run (src/colab_coder/train_ultra.py not present on this slice branch) ==="
    }

    Write-Host ""
    Write-Host "All smoke checks passed."
    exit 0
} finally {
    Pop-Location
}
