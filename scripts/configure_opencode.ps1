[CmdletBinding()]
param(
    [string]$BaseUrl = 'http://127.0.0.1:8000/v1',
    [string]$ApiKey = 'pcoder-local',
    [string]$ConfigPath = '',
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($ConfigPath)) {
    $ConfigPath = Join-Path $HOME '.config\opencode\opencode.json'
}

$cleanUrl = $BaseUrl.Trim().TrimEnd('/')
if (-not $cleanUrl.EndsWith('/v1')) {
    $cleanUrl = "$cleanUrl/v1"
}

$payloadObj = [ordered]@{
    '$schema' = 'https://opencode.ai/config.json'
    model     = 'colab-vllm/qwen38-coder'
    provider  = [ordered]@{
        'colab-vllm' = [ordered]@{
            npm     = '@ai-sdk/openai-compatible'
            name    = 'Qwen3.8-Coder v2.0.0 (Colab vLLM)'
            options = [ordered]@{
                baseURL = $cleanUrl
                apiKey  = $ApiKey
            }
            models  = [ordered]@{
                'qwen38-coder' = [ordered]@{
                    name      = 'Qwen3.8-Coder 27B v2.0.0 (32K + DPO)'
                    tool_call = $true
                    reasoning = $true
                    limit     = [ordered]@{
                        context = 32768
                        output  = 8192
                    }
                }
            }
        }
    }
}

$jsonText = $payloadObj | ConvertTo-Json -Depth 10

if (-not $DryRun) {
    $parentDir = Split-Path -Parent $ConfigPath
    if (-not (Test-Path -LiteralPath $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($ConfigPath, $jsonText + "`n", $utf8NoBom)
}

[PSCustomObject]@{
    status     = if ($DryRun) { 'dry_run' } else { 'configured' }
    configPath = $ConfigPath
    model      = 'colab-vllm/qwen38-coder'
    baseUrl    = $cleanUrl
} | ConvertTo-Json -Compress
