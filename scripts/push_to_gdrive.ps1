[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$DriveFolderName = "ColabCoder",
    [string]$OutBundlePath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $false)]
        [string[]]$ArgumentList = @()
    )

    $local:ErrorActionPreference = 'Continue'
    $maxAttempts = 4
    $rawOutput = $null
    $exitCode = 0
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        $rawOutput = & $FilePath @ArgumentList 2>&1
        $exitCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
        $joinedProbe = (@($rawOutput) | ForEach-Object { "$_" }) -join "`n"
        if ($exitCode -ne 0 -and $attempt -lt $maxAttempts -and ($joinedProbe -match 'RATE_LIMIT_EXCEEDED|rateLimitExceeded')) {
            $sleepSec = 6 * $attempt
            Write-Host "  [gdrive rate-limit] Waiting ${sleepSec}s before retry ($attempt/$maxAttempts)..."
            Start-Sleep -Seconds $sleepSec
            continue
        }
        break
    }
    $lines = @()
    foreach ($item in @($rawOutput)) {
        if ($null -ne $item) {
            $text = $item.ToString().TrimEnd("`r", "`n")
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

function Copy-CleanTree {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SourceDir,
        [Parameter(Mandatory = $true)]
        [string]$DestDir
    )

    New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
    $children = Get-ChildItem -LiteralPath $SourceDir -Force
    foreach ($child in $children) {
        if ($child.PSIsContainer) {
            if ($child.Name -eq "__pycache__" -or $child.Name.EndsWith(".egg-info")) {
                continue
            }
            Copy-CleanTree -SourceDir $child.FullName -DestDir (Join-Path $DestDir $child.Name)
        } else {
            if ($child.Extension -in @(".pyc", ".pyo", ".pyd")) {
                continue
            }
            Copy-Item -LiteralPath $child.FullName -Destination (Join-Path $DestDir $child.Name) -Force
        }
    }
}

function Normalize-ZipPathsToPosix {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ZipPath
    )

    $archive = [System.IO.Compression.ZipFile]::Open($ZipPath, [System.IO.Compression.ZipArchiveMode]::Update)
    try {
        $backslashEntries = @($archive.Entries | Where-Object { $_.FullName.Contains("\") })
        foreach ($oldEntry in $backslashEntries) {
            $posixName = $oldEntry.FullName.Replace("\", "/")
            $newEntry = $archive.CreateEntry($posixName, [System.IO.Compression.CompressionLevel]::Optimal)
            $newEntry.LastWriteTime = $oldEntry.LastWriteTime
            $inStream = $oldEntry.Open()
            try {
                $outStream = $newEntry.Open()
                try {
                    $inStream.CopyTo($outStream)
                } finally {
                    $outStream.Dispose()
                }
            } finally {
                $inStream.Dispose()
            }
            $oldEntry.Delete()
        }
    } finally {
        $archive.Dispose()
    }
}

function Get-ZipEntryNames {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ZipPath
    )

    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        return @($archive.Entries | ForEach-Object { $_.FullName })
    } finally {
        $archive.Dispose()
    }
}

function ConvertFrom-JsonItems {
    param(
        [AllowEmptyString()]
        [string]$JsonText
    )

    $trimmed = if ($null -ne $JsonText) { $JsonText.Trim() } else { "" }
    if ([string]::IsNullOrWhiteSpace($trimmed)) {
        return @()
    }
    $parsed = $trimmed | ConvertFrom-Json
    if ($null -eq $parsed) {
        return @()
    }
    if ($parsed -is [System.Array]) {
        return @($parsed)
    }
    if ($parsed.PSObject.Properties.Name -contains "files") {
        return @($parsed.files)
    }
    if ($parsed.PSObject.Properties.Name -contains "items") {
        return @($parsed.items)
    }
    return @($parsed)
}

function Extract-IdFromGdriveOutput {
    param(
        [AllowEmptyString()]
        [string]$RawText
    )

    $trimmed = if ($null -ne $RawText) { $RawText.Trim() } else { "" }
    if ([string]::IsNullOrWhiteSpace($trimmed)) {
        return ""
    }
    if ($trimmed.StartsWith("{") -or $trimmed.StartsWith("[")) {
        try {
            $obj = $trimmed | ConvertFrom-Json
            if ($obj.PSObject.Properties.Name -contains "id" -and -not [string]::IsNullOrWhiteSpace([string]$obj.id)) {
                return [string]$obj.id
            }
            if ($obj.PSObject.Properties.Name -contains "fileId" -and -not [string]::IsNullOrWhiteSpace([string]$obj.fileId)) {
                return [string]$obj.fileId
            }
        } catch {
            # Fall through to regex extraction
        }
    }
    if ($trimmed -match '(?im)(?:^|\s|["''])id["'']?\s*[:=]\s*["'']?([A-Za-z0-9_-]{15,})["'']?') {
        return $Matches[1]
    }
    if ($trimmed -match '^([A-Za-z0-9_-]{15,})$') {
        return $Matches[1]
    }
    return ""
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$resolvedZipPath = if ([string]::IsNullOrWhiteSpace($OutBundlePath)) {
    Join-Path $env:TEMP "ColabCoder_src.zip"
} else {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutBundlePath)
}

$zipParentDir = Split-Path -Parent $resolvedZipPath
if (-not [string]::IsNullOrWhiteSpace($zipParentDir) -and -not (Test-Path -LiteralPath $zipParentDir)) {
    New-Item -ItemType Directory -Path $zipParentDir -Force | Out-Null
}

$stageDir = Join-Path $env:TEMP ("ColabCoder_stage_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

try {
    $pyprojectPath = Join-Path $repoRoot "pyproject.toml"
    if (-not (Test-Path -LiteralPath $pyprojectPath)) {
        throw "Required file missing: $pyprojectPath"
    }
    Copy-Item -LiteralPath $pyprojectPath -Destination (Join-Path $stageDir "pyproject.toml") -Force

    $srcDir = Join-Path $repoRoot "src"
    if (-not (Test-Path -LiteralPath $srcDir)) {
        throw "Required directory missing: $srcDir"
    }
    Copy-CleanTree -SourceDir $srcDir -DestDir (Join-Path $stageDir "src")

    $configsDir = Join-Path $repoRoot "configs"
    if (Test-Path -LiteralPath $configsDir) {
        Copy-CleanTree -SourceDir $configsDir -DestDir (Join-Path $stageDir "configs")
    }

    $readmePath = Join-Path $repoRoot "README.md"
    if (Test-Path -LiteralPath $readmePath) {
        Copy-Item -LiteralPath $readmePath -Destination (Join-Path $stageDir "README.md") -Force
    }

    if (Test-Path -LiteralPath $resolvedZipPath) {
        Remove-Item -LiteralPath $resolvedZipPath -Force
    }

    Compress-Archive -Path (Join-Path $stageDir "*") -DestinationPath $resolvedZipPath -Force
    Normalize-ZipPathsToPosix -ZipPath $resolvedZipPath
} finally {
    if (Test-Path -LiteralPath $stageDir) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force
    }
}

if (-not (Test-Path -LiteralPath $resolvedZipPath)) {
    throw "Archive creation failed: $resolvedZipPath was not produced."
}

$zipEntries = @(Get-ZipEntryNames -ZipPath $resolvedZipPath)
if ($zipEntries -notcontains "src/colab_coder/schema.py") {
    throw "Archive validation failed: 'src/colab_coder/schema.py' missing from $resolvedZipPath. Entries: $($zipEntries -join ', ')"
}

$notebooksDir = Join-Path $repoRoot "notebooks"
$notebookFiles = @()
if (Test-Path -LiteralPath $notebooksDir) {
    $notebookFiles = @(Get-ChildItem -LiteralPath $notebooksDir -Filter "*.ipynb" -File | Sort-Object Name)
}

if ($DryRun) {
    $zipInfo = Get-Item -LiteralPath $resolvedZipPath
    $summary = [ordered]@{
        mode            = "dry_run"
        driveFolderName = $DriveFolderName
        bundlePath      = $resolvedZipPath
        bundleSizeBytes = $zipInfo.Length
        bundleEntries   = $zipEntries
        notebooksDir    = $notebooksDir
        notebooksFound  = @($notebookFiles | ForEach-Object { $_.Name })
        readyToUpload   = @("ColabCoder_src.zip") + @($notebookFiles | ForEach-Object { $_.Name })
    }
    Write-Host "=== ColabCoder Google Drive Upload Dry-Run ==="
    Write-Host ($summary | ConvertTo-Json -Depth 5)
    exit 0
}

$gdriveCmd = Get-Command gdrive -ErrorAction SilentlyContinue
if ($null -eq $gdriveCmd) {
    throw "'gdrive' CLI was not found on PATH. Install or enable the Google Drive CLI before running without -DryRun."
}

$helpRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("--help")
if ($helpRes.ExitCode -ne 0) {
    throw "Failed to inspect 'gdrive --help': $($helpRes.Output)"
}

$useNamespaceCli = ($helpRes.Output -match '(?m)^\s*mutate\b') -and ($helpRes.Output -match '(?m)^\s*readonly\b')
$useFilesCli = ($helpRes.Output -match '(?m)^\s*files\b')

if (-not $useNamespaceCli -and -not $useFilesCli) {
    $filesHelpProbe = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "--help")
    if ($filesHelpProbe.ExitCode -eq 0) {
        $useFilesCli = $true
    } else {
        throw "Unsupported 'gdrive' CLI variant. Expected either 'readonly/mutate' namespaces or 'gdrive files' subcommands."
    }
}

$uploadQueue = @(
    [PSCustomObject]@{
        Name     = [System.IO.Path]::GetFileName($resolvedZipPath)
        FullPath = $resolvedZipPath
        IsColab  = $false
    }
)
foreach ($nb in $notebookFiles) {
    $uploadQueue += [PSCustomObject]@{
        Name     = $nb.Name
        FullPath = $nb.FullName
        IsColab  = $true
    }
}

$uploadedResults = @()

if ($useNamespaceCli) {
    $authCheck = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("readonly", "ls", "--max", "1", "--json")
    if ($authCheck.ExitCode -ne 0) {
        throw "Google Drive authentication check failed. Run 'gdrive auth login' or sign in first. Details: $($authCheck.Output)"
    }

    $folderSearch = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("readonly", "search", "--name-exact", $DriveFolderName, "--type", "folder", "--json")
    if ($folderSearch.ExitCode -ne 0) {
        throw "Failed searching for Drive folder '$DriveFolderName': $($folderSearch.Output)"
    }

    $folderId = ""
    foreach ($candidate in @(ConvertFrom-JsonItems -JsonText $folderSearch.Output)) {
        if ($null -ne $candidate -and $candidate.PSObject.Properties.Name -contains "id") {
            $folderId = [string]$candidate.id
            if (-not [string]::IsNullOrWhiteSpace($folderId)) {
                break
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($folderId)) {
        Write-Host "Creating Google Drive folder '$DriveFolderName'..."
        $mkdirRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("mutate", "mkdir", $DriveFolderName)
        if ($mkdirRes.ExitCode -ne 0) {
            throw "Failed creating Drive folder '$DriveFolderName': $($mkdirRes.Output)"
        }
        $folderId = Extract-IdFromGdriveOutput -RawText $mkdirRes.Output
        if ([string]::IsNullOrWhiteSpace($folderId)) {
            $reSearch = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("readonly", "search", "--name-exact", $DriveFolderName, "--type", "folder", "--json")
            foreach ($candidate in @(ConvertFrom-JsonItems -JsonText $reSearch.Output)) {
                if ($null -ne $candidate -and $candidate.PSObject.Properties.Name -contains "id") {
                    $folderId = [string]$candidate.id
                    if (-not [string]::IsNullOrWhiteSpace($folderId)) {
                        break
                    }
                }
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($folderId)) {
        throw "Unable to resolve Google Drive folder ID for '$DriveFolderName'."
    }

    $existingByName = @{}
    $lsFolder = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("readonly", "ls", $folderId, "--max", "200", "--json")
    if ($lsFolder.ExitCode -eq 0) {
        foreach ($entry in @(ConvertFrom-JsonItems -JsonText $lsFolder.Output)) {
            if ($null -ne $entry -and ($entry.PSObject.Properties.Name -contains "name") -and ($entry.PSObject.Properties.Name -contains "id")) {
                $existingByName[[string]$entry.name] = [string]$entry.id
            }
        }
    }

    foreach ($item in $uploadQueue) {
        $searchKey = if ($item.IsColab) { [System.IO.Path]::GetFileNameWithoutExtension($item.Name) } else { $item.Name }
        $existingId = ""
        if ($existingByName.ContainsKey($item.Name)) {
            $existingId = $existingByName[$item.Name]
        } elseif ($existingByName.ContainsKey($searchKey)) {
            $existingId = $existingByName[$searchKey]
        }

        if (-not [string]::IsNullOrWhiteSpace($existingId)) {
            Write-Host "Updating '$($item.Name)' in Drive folder '$DriveFolderName' ($existingId)..."
            $updateArgs = @("mutate", "update", $existingId, $item.FullPath)
            if ($item.IsColab) {
                $updateArgs += @("--mime-type", "application/vnd.google.colaboratory")
            }
            $upRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList $updateArgs
            if ($upRes.ExitCode -ne 0) {
                throw "Failed updating '$($item.Name)': $($upRes.Output)"
            }
            $fileId = $existingId
        } else {
            Write-Host "Uploading '$($item.Name)' to Drive folder '$DriveFolderName' ($folderId)..."
            $uploadArgs = @("mutate", "upload", $item.FullPath, "--parent", $folderId)
            if ($item.IsColab) {
                $uploadArgs += @("--mime-type", "application/vnd.google.colaboratory")
            }
            $upRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList $uploadArgs
            if ($upRes.ExitCode -ne 0) {
                throw "Failed uploading '$($item.Name)': $($upRes.Output)"
            }
            $fileId = Extract-IdFromGdriveOutput -RawText $upRes.Output
            if ([string]::IsNullOrWhiteSpace($fileId)) {
                $refreshLs = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("readonly", "ls", $folderId, "--max", "200", "--json")
                if ($refreshLs.ExitCode -eq 0) {
                    foreach ($entry in @(ConvertFrom-JsonItems -JsonText $refreshLs.Output)) {
                        if ($null -ne $entry -and ($entry.PSObject.Properties.Name -contains "name") -and ($entry.PSObject.Properties.Name -contains "id")) {
                            if ([string]$entry.name -eq $item.Name -or [string]$entry.name -eq $searchKey) {
                                $fileId = [string]$entry.id
                                break
                            }
                        }
                    }
                }
            }
        }

        $uploadedResults += [PSCustomObject]@{
            Name     = $item.Name
            FileId   = $fileId
            IsColab  = $item.IsColab
            ColabUrl = if ($item.IsColab -and -not [string]::IsNullOrWhiteSpace($fileId)) { "https://colab.research.google.com/drive/$fileId" } else { "" }
            DriveUrl = if (-not [string]::IsNullOrWhiteSpace($fileId)) { "https://drive.google.com/file/d/$fileId/view" } else { "" }
        }
    }
} else {
    $acctRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("account", "list")
    if ($acctRes.ExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($acctRes.Output)) {
        throw "No authenticated account found in 'gdrive'. Run 'gdrive account add' first. Details: $($acctRes.Output)"
    }

    $escapedFolder = $DriveFolderName.Replace("'", "\'")
    $folderQuery = "name = '$escapedFolder' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    $listFolderRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "list", "--query", $folderQuery, "--skip-header", "--field-separator", "`t")
    if ($listFolderRes.ExitCode -ne 0) {
        throw "Failed listing Drive folders: $($listFolderRes.Output)"
    }

    $folderId = ""
    if ($listFolderRes.Lines.Count -gt 0) {
        $cols = $listFolderRes.Lines[0] -split "`t"
        if ($cols.Count -ge 1) {
            $folderId = $cols[0].Trim()
        }
    }

    if ([string]::IsNullOrWhiteSpace($folderId)) {
        Write-Host "Creating Google Drive folder '$DriveFolderName'..."
        $mkdirRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "mkdir", $DriveFolderName, "--print-only-id")
        if ($mkdirRes.ExitCode -ne 0) {
            throw "Failed creating Drive folder '$DriveFolderName': $($mkdirRes.Output)"
        }
        $folderId = $mkdirRes.Output.Trim()
    }

    $existingByName = @{}
    $existingListRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "list", "--parent", $folderId, "--skip-header", "--field-separator", "`t")
    if ($existingListRes.ExitCode -eq 0) {
        foreach ($row in $existingListRes.Lines) {
            $cols = $row -split "`t"
            if ($cols.Count -ge 2) {
                $existingByName[$cols[1].Trim()] = $cols[0].Trim()
            }
        }
    }

    foreach ($item in $uploadQueue) {
        if ($existingByName.ContainsKey($item.Name)) {
            $fileId = $existingByName[$item.Name]
            Write-Host "Updating '$($item.Name)' ($fileId)..."
            $upRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "update", $fileId, $item.FullPath)
            if ($upRes.ExitCode -ne 0) {
                throw "Failed updating '$($item.Name)': $($upRes.Output)"
            }
        } else {
            Write-Host "Uploading '$($item.Name)' to folder '$DriveFolderName' ($folderId)..."
            $upRes = Invoke-NativeCapture -FilePath $gdriveCmd.Source -ArgumentList @("files", "upload", $item.FullPath, "--parent", $folderId, "--print-only-id")
            if ($upRes.ExitCode -ne 0) {
                throw "Failed uploading '$($item.Name)': $($upRes.Output)"
            }
            $fileId = Extract-IdFromGdriveOutput -RawText $upRes.Output
        }

        $uploadedResults += [PSCustomObject]@{
            Name     = $item.Name
            FileId   = $fileId
            IsColab  = $item.IsColab
            ColabUrl = if ($item.IsColab -and -not [string]::IsNullOrWhiteSpace($fileId)) { "https://colab.research.google.com/drive/$fileId" } else { "" }
            DriveUrl = if (-not [string]::IsNullOrWhiteSpace($fileId)) { "https://drive.google.com/file/d/$fileId/view" } else { "" }
        }
    }
}

Write-Host ""
Write-Host "=== Upload Complete (Drive Folder: $DriveFolderName / ID: $folderId) ==="
foreach ($resItem in $uploadedResults) {
    if ($resItem.IsColab -and -not [string]::IsNullOrWhiteSpace($resItem.ColabUrl)) {
        Write-Host "  [Notebook] $($resItem.Name) -> $($resItem.ColabUrl)"
    } else {
        Write-Host "  [Bundle]   $($resItem.Name) -> $($resItem.DriveUrl)"
    }
}
exit 0
