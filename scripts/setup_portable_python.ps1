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
        $oldProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $downloadUrl -OutFile $zipPath -UseBasicParsing
        $ProgressPreference = $oldProgress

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
        $oldProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing
        $ProgressPreference = $oldProgress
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
