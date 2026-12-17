[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [string]$WslDistro = "Ubuntu"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $false)]
        [string[]]$ArgumentList = @()
    )

    $local:ErrorActionPreference = 'Continue'
    $rawOutput = & $FilePath @ArgumentList 2>&1
    $exitCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
    $lines = @()
    foreach ($item in @($rawOutput)) {
        if ($null -ne $item) {
            $text = ($item.ToString() -replace "`0", "").TrimEnd("`r", "`n")
            if ($text.Length -gt 0) {
                $lines += $text
            }
        }
    }
    return [PSCustomObject]@{
        ExitCode = $exitCode
        Output   = ($lines -join [Environment]::NewLine)
        Lines    = $lines
    }
}

function Get-InstalledWslDistros {
    $wslCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if ($null -eq $wslCmd) {
        return @()
    }
    $res = Invoke-NativeCapture -FilePath $wslCmd.Source -ArgumentList @("-l", "-q")
    if ($res.ExitCode -ne 0) {
        return @()
    }
    $distros = @()
    foreach ($line in $res.Lines) {
        $clean = ($line -replace "`0", "").Trim()
        if ($clean.Length -gt 0) {
            $distros += $clean
        }
    }
    return $distros
}

function Test-WslExecutable {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Distro,
        [Parameter(Mandatory = $true)]
        [string]$RelativeHomeBin
    )

    $script = "if [ -x `"`$HOME/$RelativeHomeBin`" ]; then printf 'present'; else printf 'missing'; fi"
    $res = Invoke-NativeCapture -FilePath "wsl.exe" -ArgumentList @("-d", $Distro, "--", "sh", "-c", $script)
    if ($res.ExitCode -ne 0) {
        return $false
    }
    return ($res.Output.Trim() -eq "present")
}

$localUvCmd = Get-Command uv -ErrorAction SilentlyContinue
$wslExeCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue

$localUvAvailable = ($null -ne $localUvCmd)
$wslAvailable = ($null -ne $wslExeCmd)
$installedDistros = if ($wslAvailable) { @(Get-InstalledWslDistros) } else { @() }
$distroPresent = $false
foreach ($d in $installedDistros) {
    if ($d.Equals($WslDistro, [System.StringComparison]::OrdinalIgnoreCase)) {
        $distroPresent = $true
        break
    }
}

$wslUvPresent = $false
$wslColabPresent = $false
if ($wslAvailable -and $distroPresent) {
    $wslUvPresent = Test-WslExecutable -Distro $WslDistro -RelativeHomeBin ".local/bin/uv"
    $wslColabPresent = Test-WslExecutable -Distro $WslDistro -RelativeHomeBin ".local/bin/colab"
}

if ($CheckOnly) {
    $statusReport = [ordered]@{
        mode                = "check_only"
        localUvAvailable    = $localUvAvailable
        localUvPath         = if ($localUvAvailable) { $localUvCmd.Source } else { "" }
        wslAvailable        = $wslAvailable
        wslDistro           = $WslDistro
        wslDistroPresent    = $distroPresent
        installedWslDistros = $installedDistros
        wslUvInstalled      = $wslUvPresent
        wslColabInstalled   = $wslColabPresent
        bridgeReady         = ($localUvAvailable -and $wslAvailable -and $distroPresent -and $wslUvPresent -and $wslColabPresent)
    }

    Write-Host "=== ColabCoder Local WSL2 Bridge Status ==="
    Write-Host ($statusReport | ConvertTo-Json -Depth 4)
    exit 0
}

if (-not $localUvAvailable) {
    throw "Local 'uv' CLI was not found on Windows PATH. Install uv first: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
}

if (-not $wslAvailable) {
    throw "'wsl.exe' is not available on this Windows machine. Enable WSL2 with: wsl --install -d $WslDistro"
}

if (-not $distroPresent) {
    $availableList = if ($installedDistros.Count -gt 0) { ($installedDistros -join ", ") } else { "<none>" }
    throw "WSL distro '$WslDistro' was not found. Installed distros: $availableList. Install with: wsl --install -d $WslDistro"
}

if (-not $wslUvPresent) {
    Write-Host "[1/3] Installing uv inside WSL2 distro '$WslDistro'..."
    $installUvCmd = 'set -eu; curl -LsSf https://astral.sh/uv/install.sh | sh'
    $uvInstallRes = Invoke-NativeCapture -FilePath "wsl.exe" -ArgumentList @("-d", $WslDistro, "--", "sh", "-c", $installUvCmd)
    if ($uvInstallRes.ExitCode -ne 0) {
        throw "Failed to install uv inside WSL ($WslDistro): $($uvInstallRes.Output)"
    }
} else {
    Write-Host "[1/3] uv is already installed inside WSL2 ('$WslDistro')."
}

Write-Host "[2/3] Installing google-colab-cli with Python 3.12 via uv tool..."
$installColabCmd = 'set -eu; "$HOME/.local/bin/uv" tool install --python 3.12 google-colab-cli --force'
$colabInstallRes = Invoke-NativeCapture -FilePath "wsl.exe" -ArgumentList @("-d", $WslDistro, "--", "sh", "-c", $installColabCmd)
if ($colabInstallRes.ExitCode -ne 0) {
    throw "Failed to install google-colab-cli inside WSL ($WslDistro): $($colabInstallRes.Output)"
}

Write-Host "[3/3] Verifying ~/.local/bin/colab --help..."
$verifyColabCmd = 'set -eu; "$HOME/.local/bin/colab" --help'
$verifyRes = Invoke-NativeCapture -FilePath "wsl.exe" -ArgumentList @("-d", $WslDistro, "--", "sh", "-c", $verifyColabCmd)
if ($verifyRes.ExitCode -ne 0) {
    throw "Verification of ~/.local/bin/colab --help failed: $($verifyRes.Output)"
}

Write-Host ""
Write-Host "=== WSL2 Google Colab CLI Bridge Ready ==="
Write-Host "Next steps:"
Write-Host "  1. Authenticate Colab CLI:"
Write-Host "     wsl -d $WslDistro -- ~/.local/bin/colab login"
Write-Host "  2. Open SSH tunnel to Colab Pro L4 vLLM server (port 8000):"
Write-Host "     wsl -d $WslDistro -- ~/.local/bin/colab ssh -- -L 8000:127.0.0.1:8000"
Write-Host "  3. Point VS Code (Roo Code / Cline / Continue) to http://127.0.0.1:8000/v1 using configs/vscode_agent_provider.json"
exit 0
