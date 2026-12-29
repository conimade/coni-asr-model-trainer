<#
.SYNOPSIS
  Assemble the portable SenseVoice Personal Studio release folder.

.DESCRIPTION
  Builds `sensevoice-studio.exe` in release mode and copies it next to the
  `python_worker/` scripts (and the optional embedded `python_worker/runtime`)
  so the app launches the training worker purely via relative paths.
  Then, unless -SkipInstaller is passed, packages the assembled folder into a
  per-user NSIS installer at dist/SenseVoiceStudio-Setup-<version>.exe.

  The resulting folder layout:
    dist/SenseVoiceStudio/
      sensevoice-studio.exe
      README_DEPLOY.txt
      python_worker/
        run_finetune.py
        export_int8_onnx.py
        requirements.txt
        README.md
        runtime/            (optional, produced by scripts/setup_portable_python.ps1)
    dist/SenseVoiceStudio-Setup-<version>.exe   (NSIS installer)

  Note: models/ (SenseVoice ONNX + silero_vad.onnx) are user-supplied assets and
  are NOT bundled automatically; place them under the project directory
  (`<project>/models/sensevoice-small/`) or point SVAS_MODEL_DIR at them.

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1 -SkipInstaller
#>
[CmdletBinding()]
param(
    [string]$OutputDir = (Join-Path $PSScriptRoot "..\dist\SenseVoiceStudio"),
    [switch]$SkipCargoBuild,
    [switch]$IncludeRuntime,
    [switch]$SkipInstaller,
    [string]$MakensisPath = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$OutputDir = [System.IO.Path]::GetFullPath($OutputDir)

Push-Location $repoRoot
try {
    if (-not $SkipCargoBuild) {
        Write-Host "==> cargo build --release --bin sensevoice-studio" -ForegroundColor Cyan
        cargo build --release --bin sensevoice-studio
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    }

    $exe = Join-Path $repoRoot "target\release\sensevoice-studio.exe"
    if (-not (Test-Path $exe)) { throw "release exe not found: $exe" }

    Write-Host "==> Assembling release folder: $OutputDir" -ForegroundColor Cyan
    if (Test-Path $OutputDir) { Remove-Item -Recurse -Force $OutputDir }
    New-Item -ItemType Directory -Force $OutputDir | Out-Null

    Copy-Item $exe (Join-Path $OutputDir "sensevoice-studio.exe")

    $workerSrc = Join-Path $repoRoot "python_worker"
    $workerDst = Join-Path $OutputDir "python_worker"
    New-Item -ItemType Directory -Force $workerDst | Out-Null
    foreach ($name in "run_finetune.py", "export_int8_onnx.py", "requirements.txt", "README.md") {
        $src = Join-Path $workerSrc $name
        if (Test-Path $src) { Copy-Item $src (Join-Path $workerDst $name) }
    }

    if ($IncludeRuntime) {
        $runtime = Join-Path $workerSrc "runtime"
        if (-not (Test-Path (Join-Path $runtime "python.exe"))) {
            throw "python_worker/runtime/python.exe not found. Run scripts/setup_portable_python.ps1 first."
        }
        Write-Host "==> Copying embedded Python runtime" -ForegroundColor Cyan
        Copy-Item $runtime (Join-Path $workerDst "runtime") -Recurse -Force
        # Drop pip cache / caches that are not needed at runtime.
        Get-ChildItem -Path (Join-Path $workerDst "runtime") -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    } else {
        Write-Host "Skipped embedded Python runtime (use -IncludeRuntime to bundle it)." -ForegroundColor Yellow
    }

    $deployNote = @"
SenseVoice Personal Studio - 便携版启动说明
===========================================
1. 双击 sensevoice-studio.exe 启动图形界面。
2. 训练/导出阶段由同目录 python_worker\run_finetune.py 与 export_int8_onnx.py 完成：
   - 若存在 python_worker\runtime\python.exe（运行 scripts\setup_portable_python.ps1 生成），
     主程序会自动通过相对路径调用，无需系统安装 Python；
   - 否则依次尝试环境变量 SVAS_PYTHON 与 PATH 中的 python。
3. 模型文件需放到 <项目目录>\models\sensevoice-small\（model_quant.onnx / tokens.txt / am.mvn）
   与 models\silero_vad.onnx，或用 SVAS_MODEL_DIR 指定目录。
4. 离线演示链路可设置环境变量 SVAS_DRY_RUN=1（不加载真实 torch/ONNX 模型）。
"@
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path $OutputDir "README_DEPLOY.txt"), $deployNote, $utf8NoBom)
    Write-Host "==> Release folder ready: $OutputDir" -ForegroundColor Green

    if (-not $SkipInstaller) {
        $installerScript = Join-Path $PSScriptRoot "build_installer.ps1"
        $installerParams = @{ SourceDir = $OutputDir }
        if ($MakensisPath) { $installerParams.MakensisPath = $MakensisPath }
        & $installerScript @installerParams
    } else {
        Write-Host "Skipped NSIS installer (use -SkipInstaller only when a portable folder is enough)." -ForegroundColor Yellow
    }
} finally {
    Pop-Location
}
