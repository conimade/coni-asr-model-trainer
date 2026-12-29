<#
.SYNOPSIS
  Build the green/portable Python runtime for SenseVoice Personal Studio.

.DESCRIPTION
  Downloads the official Windows Embeddable Python zip, extracts it into
  `python_worker/runtime/`, enables site-packages, installs pip and then
  installs CPU-only PyTorch plus the training/export requirements from
  `python_worker/requirements.txt`.

  The Rust shell automatically prefers `python_worker/runtime/python.exe`
  (relative to the executable, then repo root) so end users never need a
  globally installed Python.

  NOTE: The full training runtime is large (~2-3 GB after installing torch,
  ms-swift, funasr and onnxruntime). Use -SkipDeps to only produce the base
  interpreter (useful for verifying the layout/launch path).

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\setup_portable_python.ps1

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\setup_portable_python.ps1 -SkipDeps
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.11.9",
    [string]$RuntimeDir = (Join-Path $PSScriptRoot "..\python_worker\runtime"),
    [string]$WorkerDir = (Join-Path $PSScriptRoot "..\python_worker"),
    [switch]$SkipDeps,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$msg) {
    Write-Host "==> $msg" -ForegroundColor Cyan
}

$script:EffectiveProxy = if ($env:HTTPS_PROXY) { $env:HTTPS_PROXY } elseif ($env:HTTP_PROXY) { $env:HTTP_PROXY } elseif ($env:ALL_PROXY) { $env:ALL_PROXY } else { "" }

# Locate aria2c, auto-installing it when missing (winget > choco > scoop > portable zip).
function Resolve-Aria2Exe {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\aria2c.exe"),
        (Join-Path $env:ProgramFiles "aria2\aria2c.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "aria2\aria2c.exe"),
        (Join-Path $env:USERPROFILE "scoop\shims\aria2c.exe"),
        (Join-Path $env:ChocolateyInstall "bin\aria2c.exe")
    )
    $find = {
        $cmd = Get-Command aria2c -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        foreach ($c in $candidates) { if ($c -and (Test-Path $c)) { return $c } }
        return $null
    }
    $exe = & $find
    if ($exe) { return $exe }
    Write-Host "aria2c not found — installing aria2 automatically..." -ForegroundColor Yellow
    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host "==> winget install aria2.aria2" -ForegroundColor Cyan
            & winget install --id aria2.aria2 -e --source winget --silent --accept-package-agreements --accept-source-agreements --disable-interactivity 2>&1 | ForEach-Object { Write-Host $_ }
            try {
                $machine = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
                $user = [System.Environment]::GetEnvironmentVariable("Path", "User")
                $parts = @($machine, $user) | Where-Object { $_ }
                if ($parts) { $env:Path = ($parts -join ";") }
            } catch { }
            $exe = & $find
            if ($exe) { return $exe }
        }
        if (Get-Command choco -ErrorAction SilentlyContinue) {
            & choco install aria2 -y --no-progress 2>&1 | ForEach-Object { Write-Host $_ }
            $exe = & $find
            if ($exe) { return $exe }
        }
        if (Get-Command scoop -ErrorAction SilentlyContinue) {
            & scoop install aria2 2>&1 | ForEach-Object { Write-Host $_ }
            $exe = & $find
            if ($exe) { return $exe }
        }
    } catch {
        Write-Host "Package-manager install of aria2 failed: $_" -ForegroundColor Yellow
    } finally {
        $ErrorActionPreference = $oldEap
    }
    # Portable fallback: download official aria2 zip next to python_worker tools.
    try {
        $toolsDir = Join-Path (Split-Path -Parent $WorkerDir) "tools\aria2"
        $tmpZip = Join-Path $env:TEMP "aria2-1.37.0-win-64bit-build1.zip"
        $url = "https://github.com/aria2/aria2/releases/download/release-1.37.0/aria2-1.37.0-win-64bit-build1.zip"
        if (-not (Test-Path $tmpZip)) {
            if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
                $c = @("-L", "--fail", "--retry", "5", "--retry-delay", "3", "--progress-bar", "-o", $tmpZip)
                if ($script:EffectiveProxy) { $c += @("-x", $script:EffectiveProxy) }
                $c += $url
                & curl.exe @c
                if ($LASTEXITCODE -ne 0) { throw "curl exit $LASTEXITCODE" }
            } else {
                if ($script:EffectiveProxy) { Invoke-WebRequest -Uri $url -OutFile $tmpZip -UseBasicParsing -Proxy $script:EffectiveProxy }
                else { Invoke-WebRequest -Uri $url -OutFile $tmpZip -UseBasicParsing }
            }
        }
        $tmpDir = Join-Path $env:TEMP ("aria2_extract_" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force $tmpDir | Out-Null
        try {
            Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force
            $exeFile = Get-ChildItem $tmpDir -Recurse -Filter "aria2c.exe" | Select-Object -First 1
            if (-not $exeFile) { throw "aria2c.exe missing in archive" }
            New-Item -ItemType Directory -Force $toolsDir | Out-Null
            Copy-Item (Join-Path $exeFile.DirectoryName "*") $toolsDir -Recurse -Force
            $portable = Join-Path $toolsDir "aria2c.exe"
            if (Test-Path $portable) { return $portable }
        } finally {
            if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
        }
    } catch {
        Write-Host "Automatic aria2 install failed: $_" -ForegroundColor Yellow
    }
    return $null
}

# Resumable, progress-showing download: aria2c (auto-installed when missing)
# > curl.exe > Invoke-WebRequest.
function Invoke-Download([string]$url, [string]$dest) {
    if (Test-Path $dest) { return }
    $dir = Split-Path -Parent $dest
    $name = Split-Path -Leaf $dest
    New-Item -ItemType Directory -Force $dir | Out-Null
    $aria2 = Resolve-Aria2Exe
    if ($aria2) {
        $a = @(
            "--continue=true", "--allow-overwrite=true", "--auto-file-renaming=false",
            "--split=8", "--max-connection-per-server=8", "--min-split-size=1M",
            "--max-tries=0", "--retry-wait=2", "--connect-timeout=15", "--timeout=30",
            "--lowest-speed-limit=5K", "--file-allocation=none",
            "--summary-interval=1", "--console-log-level=notice",
            "--dir=$dir", "--out=$name"
        )
        if ($script:EffectiveProxy) { $a += "--all-proxy=$($script:EffectiveProxy)" }
        $a += $url
        & $aria2 @a
        if ($LASTEXITCODE -ne 0) { throw "aria2c failed ($LASTEXITCODE) downloading $url" }
    } elseif (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        $c = @("-L", "--fail", "--retry", "10", "--retry-delay", "3", "-C", "-", "--progress-bar")
        if ($script:EffectiveProxy) { $c += @("-x", $script:EffectiveProxy) }
        $c += @("-o", $dest, $url)
        & curl.exe @c
        if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) downloading $url" }
    } else {
        $old = $ProgressPreference
        $ProgressPreference = 'Continue'
        try {
            if ($script:EffectiveProxy) { Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing -Proxy $script:EffectiveProxy }
            else { Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing }
        } finally { $ProgressPreference = $old }
    }
}

$RuntimeDir = [System.IO.Path]::GetFullPath($RuntimeDir)
$WorkerDir = [System.IO.Path]::GetFullPath($WorkerDir)
$requirements = Join-Path $WorkerDir "requirements.txt"
if (-not (Test-Path $requirements)) {
    throw "requirements.txt not found: $requirements"
}

if ((Test-Path $RuntimeDir) -and -not $Force) {
    $existing = Join-Path $RuntimeDir "python.exe"
    if (Test-Path $existing) {
        Write-Host "Portable runtime already exists: $RuntimeDir" -ForegroundColor Yellow
        Write-Host "Use -Force to rebuild it." -ForegroundColor Yellow
        if ($SkipDeps) { return }
        $py = $existing
        $rebuild = $false
    } else {
        $rebuild = $true
    }
} else {
    $rebuild = $true
}

if ($rebuild) {
    $versionTag = ($PythonVersion -replace '\.', '')
    $zipName = "python-$PythonVersion-embed-amd64.zip"
    $downloadUrl = "https://www.python.org/ftp/python/$PythonVersion/$zipName"
    $tmpRoot = Join-Path $env:TEMP ("sv_pyembed_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $tmpRoot | Out-Null
    $zipPath = Join-Path $tmpRoot $zipName
    try {
        Write-Step "Downloading $downloadUrl"
        Invoke-Download $downloadUrl $zipPath

        if (Test-Path $RuntimeDir) {
            Remove-Item -Recurse -Force $RuntimeDir
        }
        New-Item -ItemType Directory -Force $RuntimeDir | Out-Null
        Write-Step "Extracting embeddable Python into $RuntimeDir"
        Expand-Archive -Path $zipPath -DestinationPath $RuntimeDir -Force

        # Enable the standard library's site module and site-packages.
        $pth = Get-ChildItem -Path $RuntimeDir -Filter "python*._pth" | Select-Object -First 1
        if (-not $pth) { throw "python*._pth not found after extraction" }
        $lines = Get-Content $pth.FullName
        $out = New-Object System.Collections.Generic.List[string]
        $sawImportSite = $false
        foreach ($line in $lines) {
            if ($line.Trim() -eq "#import site") {
                $out.Add("import site")
                $sawImportSite = $true
            } elseif ($line -match '^\s*import site\s*$') {
                $out.Add("import site")
                $sawImportSite = $true
            } else {
                $out.Add($line)
            }
        }
        if (-not $sawImportSite) { $out.Add("import site") }
        if (-not ($out | Where-Object { $_ -match '^Lib\\site-packages\s*$' })) {
            $out.Insert(0, "Lib\site-packages")
        }
        if (-not ($out | Where-Object { $_ -match '^\.\\?$' -or $_ -match '^\.$' })) {
            $out.Insert(0, ".")
        }
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($pth.FullName, ($out -join "`r`n") + "`r`n", $utf8NoBom)
        Write-Step "Patched $($pth.Name) for site-packages"
    } finally {
        if (Test-Path $tmpRoot) { Remove-Item -Recurse -Force $tmpRoot }
    }

    $py = Join-Path $RuntimeDir "python.exe"
    if (-not (Test-Path $py)) { throw "python.exe not found at $py after extraction" }

    # Bootstrap pip via ensurepip is unavailable in embeddable builds, so use get-pip.py.
    Write-Step "Installing pip"
    $getPip = Join-Path $env:TEMP "sv_get-pip.py"
    try {
        Invoke-Download "https://bootstrap.pypa.io/get-pip.py" $getPip
        & $py $getPip --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed with exit code $LASTEXITCODE" }
    } finally {
        if (Test-Path $getPip) { Remove-Item -Force $getPip }
    }
}

if ($SkipDeps) {
    Write-Host "Skipped dependency installation (-SkipDeps)." -ForegroundColor Yellow
    & $py --version
    return
}

Write-Step "Upgrading pip"
& $py -m pip install --upgrade pip --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

Write-Step "Installing CPU-only PyTorch"
& $py -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "torch install failed" }

Write-Step "Installing training/export requirements"
& $py -m pip install -r $requirements --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "requirements install failed" }

Write-Step "Verifying imports"
& $py -c "import torch, onnxruntime, funasr; print('torch', torch.__version__, 'ORT', onnxruntime.__version__)"
if ($LASTEXITCODE -ne 0) { throw "runtime import verification failed" }

Write-Step "Portable Python runtime ready at $RuntimeDir"
Write-Host "Total size (MB): $([math]::Round(((Get-ChildItem -Recurse $RuntimeDir | Measure-Object Length -Sum).Sum / 1MB), 1))" -ForegroundColor Green
