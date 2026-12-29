<#
.SYNOPSIS
  Package the assembled SenseVoice Personal Studio release folder into a
  distributable NSIS installer (Setup.exe).

.DESCRIPTION
  Takes dist\SenseVoiceStudio (containing sensevoice-studio.exe and
  python_worker\...) and compiles scripts\installer.nsi with makensis.
  The installer is per-user (no administrator rights required):
    - installs to %LOCALAPPDATA%\Programs\SenseVoiceStudio
    - creates Start Menu and Desktop shortcuts
    - registers an uninstall entry under HKCU
    - keeps project data in Documents\SenseVoiceStudio\project

.PARAMETER BuildRelease
  Run scripts\build_release.ps1 -SkipInstaller first to (re)assemble the
  release folder before packing.

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\build_installer.ps1

.EXAMPLE
  pwsh -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -BuildRelease -Version 1.0.0
#>
[CmdletBinding()]
param(
    [string]$SourceDir = (Join-Path $PSScriptRoot "..\dist\SenseVoiceStudio"),
    [string]$OutputFile = "",
    [string]$Version = "",
    [string]$MakensisPath = "",
    [switch]$BuildRelease
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))

function Get-ProjectVersion {
    param([string]$Root)
    $lib = Join-Path $Root "src\lib.rs"
    if (Test-Path -LiteralPath $lib) {
        $text = [System.IO.File]::ReadAllText($lib)
        $m = [regex]::Match($text, 'APP_VERSION\s*:\s*&str\s*=\s*"([^"]+)"')
        if ($m.Success) { return $m.Groups[1].Value }
    }
    $cargo = Join-Path $Root "Cargo.toml"
    if (Test-Path -LiteralPath $cargo) {
        $text = [System.IO.File]::ReadAllText($cargo)
        $m = [regex]::Match($text, '(?m)^version\s*=\s*"([^"]+)"')
        if ($m.Success) { return $m.Groups[1].Value }
    }
    return "1.0.0"
}

function Resolve-Makensis {
    param([string]$Explicit, [string]$Root)
    $candidates = @()
    if ($Explicit) { $candidates += $Explicit }
    if ($env:NSIS_MAKENSIS) { $candidates += $env:NSIS_MAKENSIS }
    if ($env:NSIS_DIR) { $candidates += (Join-Path $env:NSIS_DIR 'makensis.exe') }
    if ($env:CONIME_NSIS_DIR) { $candidates += (Join-Path $env:CONIME_NSIS_DIR 'makensis.exe') }
    $cmd = Get-Command makensis.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source) { $candidates += $cmd.Source }
    $candidates += (Join-Path $Root 'tools\nsis\makensis.exe')
    $candidates += (Join-Path $Root 'windows\build\tools\nsis\makensis.exe')
    $candidates += 'C:\Program Files (x86)\NSIS\makensis.exe'
    $candidates += 'C:\Program Files\NSIS\makensis.exe'
    $candidates += 'D:\soft\NSIS\makensis.exe'
    $candidates += 'C:\NSIS\makensis.exe'
    foreach ($path in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
        $full = [System.IO.Path]::GetFullPath($path)
        if (Test-Path -LiteralPath $full) { return $full }
    }
    return $null
}

if ($BuildRelease) {
    $releaseScript = Join-Path $PSScriptRoot "build_release.ps1"
    & $releaseScript -SkipInstaller
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$SourceDir = [System.IO.Path]::GetFullPath($SourceDir)
$appExe = Join-Path $SourceDir "sensevoice-studio.exe"
if (-not (Test-Path -LiteralPath $appExe)) {
    throw "Release folder is missing sensevoice-studio.exe: $SourceDir. Run scripts\build_release.ps1 first (or pass -BuildRelease)."
}

if (-not $Version) { $Version = Get-ProjectVersion -Root $repoRoot }

$distDir = Join-Path $repoRoot "dist"
if (-not $OutputFile) {
    if (Test-Path -LiteralPath $distDir) {
        Get-ChildItem -LiteralPath $distDir -Filter 'SenseVoiceStudio-Setup-*.exe' -ErrorAction SilentlyContinue |
            Remove-Item -Force -ErrorAction SilentlyContinue
    }
    $OutputFile = Join-Path $distDir ("SenseVoiceStudio-Setup-" + $Version + ".exe")
}
$OutputFile = [System.IO.Path]::GetFullPath($OutputFile)
$outDir = Split-Path -Parent $OutputFile
if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
if (Test-Path -LiteralPath $OutputFile) { Remove-Item -LiteralPath $OutputFile -Force }

$makensis = Resolve-Makensis -Explicit $MakensisPath -Root $repoRoot
if (-not $makensis) {
    throw "makensis.exe not found. Install NSIS 3.x (or run build.cmd to auto-install it), or pass -MakensisPath."
}

$nsi = Join-Path $PSScriptRoot "installer.nsi"
if (-not (Test-Path -LiteralPath $nsi)) { throw "Installer script not found: $nsi" }

Write-Host ("==> NSIS: " + $makensis) -ForegroundColor Cyan
Write-Host ("==> Source: " + $SourceDir) -ForegroundColor Cyan
Write-Host ("==> Output: " + $OutputFile) -ForegroundColor Cyan

& $makensis /V2 `
    "/DAPP_VERSION=$Version" `
    "/DSOURCE_DIR=$SourceDir" `
    "/DOUT_FILE=$OutputFile" `
    $nsi
if ($LASTEXITCODE -ne 0) {
    throw ("makensis failed with exit code " + $LASTEXITCODE)
}
if (-not (Test-Path -LiteralPath $OutputFile)) {
    throw ("Installer was not created: " + $OutputFile)
}

$sizeMb = [Math]::Round((Get-Item -LiteralPath $OutputFile).Length / 1MB, 2)
$hash = (Get-FileHash -LiteralPath $OutputFile -Algorithm SHA256).Hash
Write-Host ("==> Installer ready: " + $OutputFile + " (" + $sizeMb + " MB)") -ForegroundColor Green
Write-Host ("    SHA256: " + $hash)
