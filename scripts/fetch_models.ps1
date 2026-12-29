<#
.SYNOPSIS
  Download the SenseVoiceSmall ONNX + Silero VAD model assets.

.DESCRIPTION
  Fetches the sherpa-onnx SenseVoiceSmall INT8 model bundle (model_quant.onnx,
  tokens.txt, am.mvn) and silero_vad.onnx from the sherpa-onnx GitHub releases
  into `<ProjectDir>/models/`. Supports a custom base URL / mirror for networks
  where GitHub is unreachable, and can also export/download from ModelScope.

  This script only downloads assets; it never deletes existing model files
  unless -Force is specified.

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -BaseUrl "https://hf-mirror.com/..."
#>
[CmdletBinding()]
param(
    [string]$ProjectDir = (Join-Path $PSScriptRoot "..\project"),
    [string]$BaseUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models",
    [string]$SenseVoiceArchive = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
    [string]$VadUrl = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    [switch]$Force,
    [switch]$SkipVad
)

$ErrorActionPreference = "Stop"
$ProjectDir = [System.IO.Path]::GetFullPath($ProjectDir)
$modelsDir = Join-Path $ProjectDir "models"
$svDir = Join-Path $modelsDir "sensevoice-small"
New-Item -ItemType Directory -Force $svDir | Out-Null

function Download-File([string]$url, [string]$dest) {
    if ((Test-Path $dest) -and -not $Force) {
        Write-Host "exists: $dest" -ForegroundColor DarkGray
        return
    }
    Write-Host "==> Downloading $url" -ForegroundColor Cyan
    $old = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
    } finally {
        $ProgressPreference = $old
    }
}

$needBundle = $Force -or -not (Test-Path (Join-Path $svDir "model_quant.onnx")) -or -not (Test-Path (Join-Path $svDir "tokens.txt")) -or -not (Test-Path (Join-Path $svDir "am.mvn"))
if ($needBundle) {
    $tmpRoot = Join-Path $env:TEMP ("sv_models_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $tmpRoot | Out-Null
    try {
        $archivePath = Join-Path $tmpRoot $SenseVoiceArchive
        Download-File "$BaseUrl/$SenseVoiceArchive" $archivePath
        Write-Host "==> Extracting bundle" -ForegroundColor Cyan
        # tar.exe ships with Windows 10/11 and handles .tar.bz2 natively.
        & tar.exe -xf $archivePath -C $tmpRoot
        if ($LASTEXITCODE -ne 0) { throw "tar extraction failed ($LASTEXITCODE)" }
        $extracted = Get-ChildItem $tmpRoot -Directory | Where-Object { Test-Path (Join-Path $_.FullName "model_quant.onnx") } | Select-Object -First 1
        if (-not $extracted) { throw "model_quant.onnx not found inside archive" }
        foreach ($name in "model_quant.onnx", "tokens.txt", "am.mvn") {
            $src = Join-Path $extracted.FullName $name
            if (-not (Test-Path $src)) { throw "missing $name in extracted bundle" }
            Copy-Item $src (Join-Path $svDir $name) -Force
        }
        Write-Host "SenseVoiceSmall bundle installed to $svDir" -ForegroundColor Green
    } finally {
        if (Test-Path $tmpRoot) { Remove-Item -Recurse -Force $tmpRoot }
    }
} else {
    Write-Host "SenseVoiceSmall bundle already present: $svDir" -ForegroundColor DarkGray
}

if (-not $SkipVad) {
    $vadDest = Join-Path $modelsDir "silero_vad.onnx"
    Download-File $VadUrl $vadDest
    if (Test-Path $vadDest) {
        Write-Host "Silero VAD installed: $vadDest" -ForegroundColor Green
    }
}
Write-Host "Done. Set SVAS_MODEL_DIR to `"$svDir`" if you want to override the project-local path." -ForegroundColor Cyan
