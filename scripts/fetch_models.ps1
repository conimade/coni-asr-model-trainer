<#
.SYNOPSIS
  Download the SenseVoiceSmall ONNX + Silero VAD model assets with resume support.

.DESCRIPTION
  Fetches the sherpa-onnx SenseVoiceSmall INT8 model bundle (model_quant.onnx,
  tokens.txt, am.mvn) and silero_vad.onnx from the sherpa-onnx GitHub releases
  into `<ProjectDir>/models/`.

  Features:
    - Prefers `aria2c` for multi-connection downloads with real-time progress
      and true resumable downloads (-c/--continue), even across interruptions.
      The archive is persisted under `<ProjectDir>/downloads/` so a partial
      download can always be resumed later.
    - Falls back to `curl.exe` with `-C -` resume + progress bar when aria2c is
      not installed; install aria2 with `winget install aria2.aria2` for the
      best experience.
    - Supports HTTP proxies via `-Proxy` or the HTTP_PROXY / HTTPS_PROXY /
      ALL_PROXY environment variables. If no proxy is configured and the common
      local proxy `http://127.0.0.1:7897` is listening, it is used automatically
      (disable with `-NoProxy`).
    - Optional `-FetchRuntime` flag also prepares the portable Python runtime
      via scripts/setup_portable_python.ps1 (using the same proxy).

  This script only downloads/extracts assets; it never deletes existing model
  files unless -Force is specified.

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -Proxy http://127.0.0.1:7897

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -BaseUrl "https://hf-mirror.com/..." -Connections 4
#>
[CmdletBinding()]
param(
    [string]$ProjectDir = (Join-Path $PSScriptRoot "..\project"),
    [string]$BaseUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models",
    [string]$SenseVoiceArchive = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
    [string]$VadUrl = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    [string]$Proxy = "",
    [int]$Connections = 8,
    [switch]$NoProxy,
    [switch]$Force,
    [switch]$SkipVad,
    [switch]$FetchRuntime,
    [string]$PythonVersion = "3.11.9"
)

$ErrorActionPreference = "Stop"
$ProjectDir = [System.IO.Path]::GetFullPath($ProjectDir)
$modelsDir = Join-Path $ProjectDir "models"
$svDir = Join-Path $modelsDir "sensevoice-small"
$dlDir = Join-Path $ProjectDir "downloads"
New-Item -ItemType Directory -Force $svDir | Out-Null
New-Item -ItemType Directory -Force $dlDir | Out-Null

# ---- Resolve proxy -------------------------------------------------------
$effectiveProxy = $null
if (-not $NoProxy) {
    if ($Proxy) {
        $effectiveProxy = $Proxy
    } elseif ($env:HTTPS_PROXY) {
        $effectiveProxy = $env:HTTPS_PROXY
    } elseif ($env:HTTP_PROXY) {
        $effectiveProxy = $env:HTTP_PROXY
    } elseif ($env:ALL_PROXY) {
        $effectiveProxy = $env:ALL_PROXY
    } else {
        # Auto-detect a local proxy on the common Clash/Mihomo port.
        foreach ($cand in @("http://127.0.0.1:7897", "http://127.0.0.1:7890", "http://127.0.0.1:10809")) {
            try {
                $uri = [System.Uri]$cand
                $client = New-Object System.Net.Sockets.TcpClient
                $ar = $client.BeginConnect($uri.Host, $uri.Port, $null, $null)
                if ($ar.AsyncWaitHandle.WaitOne(200, $false) -and $client.Connected) {
                    $client.EndConnect($ar)
                    $client.Close()
                    $effectiveProxy = $cand
                    break
                }
                $client.Close()
            } catch { }
        }
    }
}
if ($effectiveProxy) {
    Write-Host "==> Using proxy: $effectiveProxy" -ForegroundColor Cyan
}

# ---- Pick downloader -----------------------------------------------------
$aria2 = Get-Command aria2c -ErrorAction SilentlyContinue
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $aria2) {
    Write-Host "aria2c not found; falling back to curl.exe. Install aria2 for multi-connection downloads:" -ForegroundColor Yellow
    Write-Host "  winget install aria2.aria2" -ForegroundColor Yellow
}
$downloader = if ($aria2) { "aria2c" } elseif ($curl) { "curl" } else { "webrequest" }

function Invoke-Download([string]$url, [string]$dest, [string]$label) {
    $control = $dest + ".aria2"
    # A leftover `.aria2` control file means a previous aria2 download was
    # interrupted mid-way: do NOT skip, resume it with `--continue`.
    if ((Test-Path $dest) -and -not $Force -and -not (Test-Path $control)) {
        Write-Host "exists: $dest ($([math]::Round((Get-Item $dest).Length / 1MB, 1)) MB)" -ForegroundColor DarkGray
        return
    }
    if ((Test-Path $dest) -and (Test-Path $control)) {
        Write-Host "==> Resuming partial download: $dest" -ForegroundColor Yellow
    }
    if ($Force -and (Test-Path $dest)) {
        Remove-Item -Force $dest -ErrorAction SilentlyContinue
        Remove-Item -Force ($dest + ".aria2") -ErrorAction SilentlyContinue
    }
    $destDir = Split-Path -Parent $dest
    $destName = Split-Path -Leaf $dest
    New-Item -ItemType Directory -Force $destDir | Out-Null

    Write-Host "==> Downloading $label via $downloader" -ForegroundColor Cyan
    Write-Host "    $url" -ForegroundColor DarkGray

    switch ($downloader) {
        "aria2c" {
            $a = @(
                "--continue=true",
                "--auto-file-renaming=false",
                "--allow-overwrite=true",
                "--split=$Connections",
                "--max-connection-per-server=$Connections",
                "--min-split-size=1M",
                "--max-tries=0",
                "--retry-wait=2",
                "--connect-timeout=15",
                "--timeout=30",
                "--lowest-speed-limit=10K",
                "--file-allocation=none",
                "--summary-interval=1",
                "--console-log-level=notice",
                "--show-console-readout=true",
                "--dir=$destDir",
                "--out=$destName"
            )
            if ($effectiveProxy) { $a += "--all-proxy=$effectiveProxy" }
            $a += $url
            & aria2c @a
            if ($LASTEXITCODE -ne 0) { throw "aria2c failed with exit code $LASTEXITCODE for $url" }
        }
        "curl" {
            $c = @("-L", "--fail", "--retry", "10", "--retry-delay", "3", "--speed-limit", "10240", "--speed-time", "30", "-C", "-", "--progress-bar")
            if ($effectiveProxy) { $c += @("-x", $effectiveProxy) }
            $c += @("-o", $dest, $url)
            & curl.exe @c
            if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE for $url" }
        }
        default {
            $old = $ProgressPreference
            $ProgressPreference = 'Continue'
            try {
                if ($effectiveProxy) { Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing -Proxy $effectiveProxy }
                else { Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing }
            } finally {
                $ProgressPreference = $old
            }
        }
    }
}

# ---- SenseVoiceSmall bundle ---------------------------------------------
$needBundle = $Force -or -not (Test-Path (Join-Path $svDir "model_quant.onnx")) -or -not (Test-Path (Join-Path $svDir "tokens.txt")) -or -not (Test-Path (Join-Path $svDir "am.mvn"))
if ($needBundle) {
    $archivePath = Join-Path $dlDir $SenseVoiceArchive
    Invoke-Download "$BaseUrl/$SenseVoiceArchive" $archivePath "SenseVoiceSmall bundle"

    $tmpRoot = Join-Path $dlDir ("extract_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $tmpRoot | Out-Null
    try {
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

# ---- Silero VAD ---------------------------------------------------------
if (-not $SkipVad) {
    $vadDest = Join-Path $modelsDir "silero_vad.onnx"
    Invoke-Download $VadUrl $vadDest "Silero VAD"
    if (Test-Path $vadDest) {
        Write-Host "Silero VAD installed: $vadDest" -ForegroundColor Green
    }
}

# ---- Optional portable Python runtime -----------------------------------
if ($FetchRuntime) {
    Write-Host "==> Preparing portable Python runtime" -ForegroundColor Cyan
    if ($effectiveProxy) {
        $env:HTTP_PROXY = $effectiveProxy
        $env:HTTPS_PROXY = $effectiveProxy
        $env:ALL_PROXY = $effectiveProxy
    }
    $script = Join-Path $PSScriptRoot "setup_portable_python.ps1"
    & pwsh -NoProfile -ExecutionPolicy Bypass -File $script -PythonVersion $PythonVersion
    if ($LASTEXITCODE -ne 0) { throw "setup_portable_python.ps1 failed ($LASTEXITCODE)" }
}

Write-Host "Done. Set SVAS_MODEL_DIR to `"$svDir`" if you want to override the project-local path." -ForegroundColor Cyan
