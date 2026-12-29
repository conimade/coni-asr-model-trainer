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
    - If `aria2c` is missing when a download starts, it is installed
      automatically (winget > choco > scoop > portable zip into
      `<ProjectDir>/tools/aria2/`).
    - Falls back to `curl.exe` with `-C -` resume + progress bar only if the
      automatic aria2c installation fails.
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
    [switch]$SkipOrt,
    [string]$OrtVersion = "1.22.0",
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

# ---- Locate / auto-install aria2c ---------------------------------------
function Find-Aria2Exe {
    $cmd = Get-Command aria2c -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\aria2c.exe"),
        (Join-Path $env:ProgramFiles "aria2\aria2c.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "aria2\aria2c.exe"),
        (Join-Path $env:USERPROFILE "scoop\shims\aria2c.exe"),
        (Join-Path $env:ChocolateyInstall "bin\aria2c.exe"),
        (Join-Path $ProjectDir "tools\aria2\aria2c.exe")
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    return $null
}

function Refresh-ProcessPath {
    try {
        $machine = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
        $user = [System.Environment]::GetEnvironmentVariable("Path", "User")
        $parts = @($machine, $user) | Where-Object { $_ }
        if ($parts) { $env:Path = ($parts -join ";") }
    } catch { }
}

function Ensure-Aria2Exe {
    $exe = Find-Aria2Exe
    if ($exe) { return $exe }

    Write-Host "aria2c not found — installing aria2 automatically..." -ForegroundColor Yellow

    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        # 1) winget (built into Windows 10/11)
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host "==> winget install aria2.aria2" -ForegroundColor Cyan
            & winget install --id aria2.aria2 -e --source winget --silent `
                --accept-package-agreements --accept-source-agreements --disable-interactivity 2>&1 |
                ForEach-Object { Write-Host $_ }
            Refresh-ProcessPath
            Start-Sleep -Milliseconds 500
            $exe = Find-Aria2Exe
            if ($exe) { Write-Host "aria2c installed via winget: $exe" -ForegroundColor Green; return $exe }
        }

        # 2) Chocolatey
        if (Get-Command choco -ErrorAction SilentlyContinue) {
            Write-Host "==> choco install aria2 -y" -ForegroundColor Cyan
            & choco install aria2 -y --no-progress 2>&1 | ForEach-Object { Write-Host $_ }
            Refresh-ProcessPath
            $exe = Find-Aria2Exe
            if ($exe) { Write-Host "aria2c installed via Chocolatey: $exe" -ForegroundColor Green; return $exe }
        }

        # 3) Scoop
        if (Get-Command scoop -ErrorAction SilentlyContinue) {
            Write-Host "==> scoop install aria2" -ForegroundColor Cyan
            & scoop install aria2 2>&1 | ForEach-Object { Write-Host $_ }
            Refresh-ProcessPath
            $exe = Find-Aria2Exe
            if ($exe) { Write-Host "aria2c installed via Scoop: $exe" -ForegroundColor Green; return $exe }
        }
    } catch {
        Write-Host "Package-manager install of aria2 failed: $_" -ForegroundColor Yellow
    } finally {
        $ErrorActionPreference = $oldEap
    }

    # 4) Portable fallback: download official aria2 Windows zip directly.
    $aria2Version = "1.37.0"
    $zipName = "aria2-$aria2Version-win-64bit-build1.zip"
    $url = "https://github.com/aria2/aria2/releases/download/release-$aria2Version/$zipName"
    $toolsDir = Join-Path $ProjectDir "tools\aria2"
    $tmpZip = Join-Path $dlDir $zipName
    Write-Host "==> Downloading portable aria2 $aria2Version from GitHub" -ForegroundColor Cyan
    try {
        New-Item -ItemType Directory -Force $dlDir | Out-Null
        if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
            $c = @("-L", "--fail", "--retry", "5", "--retry-delay", "3", "--progress-bar", "-o", $tmpZip)
            if ($effectiveProxy) { $c += @("-x", $effectiveProxy) }
            $c += $url
            & curl.exe @c
            if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE" }
        } else {
            $old = $ProgressPreference
            $ProgressPreference = 'Continue'
            try {
                if ($effectiveProxy) { Invoke-WebRequest -Uri $url -OutFile $tmpZip -UseBasicParsing -Proxy $effectiveProxy }
                else { Invoke-WebRequest -Uri $url -OutFile $tmpZip -UseBasicParsing }
            } finally { $ProgressPreference = $old }
        }
        $extractTmp = Join-Path $dlDir ("aria2_extract_" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force $extractTmp | Out-Null
        try {
            Expand-Archive -Path $tmpZip -DestinationPath $extractTmp -Force
            $exeFile = Get-ChildItem $extractTmp -Recurse -Filter "aria2c.exe" | Select-Object -First 1
            if (-not $exeFile) { throw "aria2c.exe not found in downloaded archive" }
            New-Item -ItemType Directory -Force $toolsDir | Out-Null
            Copy-Item (Join-Path $exeFile.DirectoryName "*") $toolsDir -Recurse -Force
        } finally {
            if (Test-Path $extractTmp) { Remove-Item -Recurse -Force $extractTmp }
        }
        $exe = Join-Path $toolsDir "aria2c.exe"
        if (Test-Path $exe) {
            Write-Host "aria2c installed portable: $exe" -ForegroundColor Green
            return $exe
        }
    } catch {
        Write-Host "Automatic aria2 download failed: $_" -ForegroundColor Yellow
    }
    return $null
}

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

    # Resolve the downloader lazily: only auto-install aria2c when a real
    # download is actually needed.
    $aria2Exe = Ensure-Aria2Exe
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if (-not $aria2Exe) {
        $fallbackName = if ($curl) { $curl.Source } else { "Invoke-WebRequest" }
        Write-Host "WARNING: aria2c unavailable even after auto-install; falling back to $fallbackName." -ForegroundColor Yellow
    }
    $downloader = if ($aria2Exe) { "aria2c" } elseif ($curl) { "curl" } else { "webrequest" }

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
            # aria2 exit codes like 5 (connection too slow / reset) are
            # recoverable: reconnect and resume from the .aria2 control file.
            $maxAttempts = 8
            for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
                & $aria2Exe @a
                if ($LASTEXITCODE -eq 0) { break }
                if ($attempt -eq $maxAttempts) {
                    throw "aria2c failed with exit code $LASTEXITCODE after $maxAttempts attempts for $url (progress kept in $control)"
                }
                Write-Host "==> aria2c interrupted (exit $LASTEXITCODE), resuming (attempt $($attempt + 1)/$maxAttempts)…" -ForegroundColor Yellow
                Start-Sleep -Seconds 3
            }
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
$hasModel = (Test-Path (Join-Path $svDir "model_quant.onnx")) -or (Test-Path (Join-Path $svDir "model.int8.onnx")) -or (Test-Path (Join-Path $svDir "model.onnx"))
$needBundle = $Force -or -not $hasModel -or -not (Test-Path (Join-Path $svDir "tokens.txt"))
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
        $extracted = Get-ChildItem $tmpRoot -Directory | Where-Object {
            (Test-Path (Join-Path $_.FullName "tokens.txt")) -and (
                (Test-Path (Join-Path $_.FullName "model.int8.onnx")) -or
                (Test-Path (Join-Path $_.FullName "model_quant.onnx")) -or
                (Test-Path (Join-Path $_.FullName "model.onnx"))
            )
        } | Select-Object -First 1
        if (-not $extracted) { throw "no SenseVoice model (model.int8.onnx / model_quant.onnx / model.onnx) found inside archive" }
        # The official sherpa-onnx bundle ships tokens.txt + model.int8.onnx +
        # model.onnx; am.mvn is optional (engine falls back to identity CMVN).
        foreach ($name in "model_quant.onnx", "model.int8.onnx", "model.onnx", "tokens.txt", "am.mvn") {
            $src = Join-Path $extracted.FullName $name
            if (Test-Path $src) {
                Copy-Item $src (Join-Path $svDir $name) -Force
            }
        }
        # Keep upstream language test wavs for real-model acceptance checks.
        $testWavs = Join-Path $extracted.FullName "test_wavs"
        if (Test-Path $testWavs) {
            $destWavs = Join-Path $modelsDir "test_wavs"
            New-Item -ItemType Directory -Force $destWavs | Out-Null
            Copy-Item (Join-Path $testWavs "*.wav") $destWavs -Force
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

# ---- ONNX Runtime DLL (required by the Rust ort loader) ------------------
if (-not $SkipOrt) {
    $ortDir = Join-Path $modelsDir "onnxruntime"
    $ortDll = Join-Path $ortDir "onnxruntime.dll"
    if ((Test-Path $ortDll) -and -not $Force) {
        Write-Host "ONNX Runtime already present: $ortDll" -ForegroundColor DarkGray
    } else {
        $ortZipName = "onnxruntime-win-x64-$OrtVersion.zip"
        $ortUrl = "https://github.com/microsoft/onnxruntime/releases/download/v$OrtVersion/$ortZipName"
        $ortZip = Join-Path $dlDir $ortZipName
        Invoke-Download $ortUrl $ortZip "ONNX Runtime $OrtVersion (win-x64)"
        $ortTmp = Join-Path $dlDir ("ort_extract_" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force $ortTmp | Out-Null
        try {
            Expand-Archive -Path $ortZip -DestinationPath $ortTmp -Force
            $inner = Get-ChildItem $ortTmp -Directory | Select-Object -First 1
            if (-not $inner) { throw "onnxruntime archive has no top-level directory" }
            $dll = Join-Path $inner.FullName "lib\onnxruntime.dll"
            if (-not (Test-Path $dll)) { throw "onnxruntime.dll not found in $($inner.FullName)\lib" }
            New-Item -ItemType Directory -Force $ortDir | Out-Null
            Copy-Item $dll $ortDll -Force
            Write-Host "ONNX Runtime installed: $ortDll" -ForegroundColor Green
        } finally {
            if (Test-Path $ortTmp) { Remove-Item -Recurse -Force $ortTmp }
        }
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
