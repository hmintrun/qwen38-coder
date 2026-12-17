[CmdletBinding()]
param(
    [string]$FolderId = $env:COLABCODER_DRIVE_FOLDER_ID,
    [string]$RunMode = "full_train",
    [switch]$Json,
    [switch]$Notify,
    [double]$StallMinutes = 75.0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-GdriveRetry {
    param([string[]]$GArgs)
    $local:ErrorActionPreference = 'Continue'
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        $raw = & gdrive @GArgs 2>&1
        $code = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
        $txt = (@($raw) | ForEach-Object { "$_" }) -join "`n"
        if ($code -eq 0) {
            return $txt
        }
        if ($attempt -lt 5 -and ($txt -match 'RATE_LIMIT_EXCEEDED|rateLimitExceeded|502|503|wsasend|connection|timeout|EOF')) {
            Start-Sleep -Seconds (5 * $attempt)
            continue
        }
        throw "gdrive $($GArgs -join ' ') failed: $txt"
    }
}

function ConvertFrom-DriveItems {
    param([string]$RawJson)
    if ([string]::IsNullOrWhiteSpace($RawJson)) { return @() }
    $obj = $RawJson | ConvertFrom-Json
    if ($null -eq $obj) { return @() }
    if ($obj -is [System.Array]) { return @($obj) }
    if ($obj.PSObject.Properties.Name -contains "files") { return @($obj.files) }
    if ($obj.PSObject.Properties.Name -contains "items") { return @($obj.items) }
    return @($obj)
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($FolderId)) {
    $searchRaw = Invoke-GdriveRetry @("readonly", "search", "--name-exact", "ColabCoder", "--type", "folder", "--json")
    $foundFolders = @(ConvertFrom-DriveItems $searchRaw)
    if ($foundFolders.Count -gt 0 -and ($foundFolders[0].PSObject.Properties.Name -contains "id")) {
        $FolderId = [string]$foundFolders[0].id
    } else {
        throw "ColabCoder Drive folder ID not specified. Pass -FolderId <ID> or set `$env:COLABCODER_DRIVE_FOLDER_ID."
    }
}
$snapDir = Join-Path $env:TEMP ("colab_watch_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $snapDir -Force | Out-Null

Push-Location $repoRoot
try {
    $rootItems = @(ConvertFrom-DriveItems (Invoke-GdriveRetry @("readonly", "ls", $FolderId, "--max", "100", "--json")))
    $byName = @{}
    foreach ($it in $rootItems) {
        if ($null -ne $it -and $it.PSObject.Properties.Name -contains "name") {
            $byName[[string]$it.name] = $it
        }
    }

    if ($byName.ContainsKey("logs")) {
        $logItems = @(ConvertFrom-DriveItems (Invoke-GdriveRetry @("readonly", "ls", [string]$byName["logs"].id, "--max", "50", "--json")))
        foreach ($lg in $logItems) {
            if ([string]$lg.name -eq "run_summary.json") {
                $null = Invoke-GdriveRetry @("readonly", "download", [string]$lg.id, "-o", (Join-Path $snapDir "run_summary.json"))
            } elseif ([string]$lg.name -eq "last_error.log") {
                ($lg | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath (Join-Path $snapDir "last_error_meta.json") -Encoding UTF8
                $null = Invoke-GdriveRetry @("readonly", "download", [string]$lg.id, "-o", (Join-Path $snapDir "last_error.log"))
            }
        }
    }

    if ($byName.ContainsKey("checkpoints")) {
        $ckptRoot = @(ConvertFrom-DriveItems (Invoke-GdriveRetry @("readonly", "ls", [string]$byName["checkpoints"].id, "--max", "100", "--json")))
        $targetList = $ckptRoot
        foreach ($c in $ckptRoot) {
            if ([string]$c.name -eq $RunMode -and [string]$c.mimeType -eq "application/vnd.google-apps.folder") {
                $targetList = @(ConvertFrom-DriveItems (Invoke-GdriveRetry @("readonly", "ls", [string]$c.id, "--max", "200", "--json")))
                break
            }
        }
        ($targetList | ConvertTo-Json -Depth 5) | Set-Content -LiteralPath (Join-Path $snapDir "checkpoints.json") -Encoding UTF8

        $bestStep = -1
        $bestId = ""
        foreach ($entry in $targetList) {
            if ([string]$entry.name -match '^checkpoint-(\d+)$') {
                $st = [int]$Matches[1]
                if ($st -gt $bestStep) {
                    $bestStep = $st
                    $bestId = [string]$entry.id
                }
            }
        }

        if (-not [string]::IsNullOrWhiteSpace($bestId)) {
            $ckptFiles = @(ConvertFrom-DriveItems (Invoke-GdriveRetry @("readonly", "ls", $bestId, "--max", "50", "--json")))
            foreach ($cf in $ckptFiles) {
                if ([string]$cf.name -eq "trainer_state.json") {
                    $null = Invoke-GdriveRetry @("readonly", "download", [string]$cf.id, "-o", (Join-Path $snapDir "trainer_state.json"))
                    break
                }
            }
        }
    }

    $pyArgs = @("run", "python", "-m", "colab_coder.monitor_colab", "--snapshot-dir", $snapDir, "--stall-minutes", "$StallMinutes")
    if ($Json) { $pyArgs += "--json" }
    if ($Notify) { $pyArgs += "--notify" }
    & uv @pyArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
    Remove-Item -LiteralPath $snapDir -Recurse -Force -ErrorAction SilentlyContinue
}
