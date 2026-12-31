#Requires -Version 5.1
<#
.SYNOPSIS
    Packages Haven Diffusion (haven-diffusion-cpp) using BarrerPack:
      - Windows NativeAOT single-file installer (HavenDiffusion-Setup-v<Version>-win-x64.exe + .sha256)
      - Optional Linux Debian package (.deb + .sha256) & portable archive (.tar.gz + .sha256) when -LinuxStageDir is passed
#>
[CmdletBinding()]
param(
    [string]$Version = "0.7.0",
    [string]$BuildDir = "",
    [string]$LinuxStageDir = "",
    [string]$BarrerPackDir = $(if ($env:BARRERPACK_DIR) { $env:BARRERPACK_DIR } else { "C:\Users\admin\source\barrerpack" }),
    [ValidateSet("fast", "balanced", "max")]
    [string]$Compression = "balanced",
    [switch]$SkipWin
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($BuildDir)) { $BuildDir = Join-Path $RepoRoot "build" }
$StageWin = Join-Path $RepoRoot "dist\win-x64"
$OutDir   = Join-Path $RepoRoot "dist"
$Manifest = Join-Path $PSScriptRoot "barrerpack.json"
$IconPath = Join-Path $RepoRoot "assets\haven-diffusion.ico"
$Helper   = Join-Path $BarrerPackDir "Invoke-BarrerPack.ps1"
$cleanVer = $Version -replace '^v', ''

if (-not (Test-Path $Helper)) { throw "BarrerPack helper not found at: $Helper" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$artifacts = @()

if (-not $SkipWin) {
    Write-Host "[haven-diffusion] Staging Windows x64 payload..." -ForegroundColor Cyan
    if (Test-Path $StageWin) { Remove-Item $StageWin -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $StageWin | Out-Null

    $srvExe = Join-Path $BuildDir "haven-diff-server.exe"
    $cliExe = Join-Path $BuildDir "haven-diff-cli.exe"
    if (-not (Test-Path $srvExe)) { throw "Missing $srvExe — build haven-diffusion-cpp first." }
    Copy-Item $srvExe $StageWin -Force
    if (Test-Path $cliExe) { Copy-Item $cliExe $StageWin -Force }

    foreach ($dll in @("libc++.dll", "libunwind.dll", "libomp.dll")) {
        $srcDll = ($env:PATH -split ';') | ForEach-Object { if ($_) { Join-Path $_ $dll } } | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $srcDll) { throw "Required runtime DLL not found in PATH: $dll" }
        Copy-Item $srcDll $StageWin -Force
    }

    if (Test-Path $IconPath) { Copy-Item $IconPath $StageWin -Force }
    foreach ($doc in @("README.md", "LICENSE", "NOTICE", "COMMERCIAL_LICENSE.md", "RESELL_COMMERCIAL_LICENSE.md")) {
        $dp = Join-Path $RepoRoot $doc
        if (Test-Path $dp) { Copy-Item $dp $StageWin -Force }
    }

    $winSetup = Join-Path $OutDir "HavenDiffusion-Setup-v$cleanVer-win-x64.exe"
    $packArgs = @{
        Target            = "win"
        ManifestPath      = $Manifest
        InputDir          = $StageWin
        OutputPath        = $winSetup
        Version           = $cleanVer
        Compression       = $Compression
        InspectAfterBuild = $true
    }
    if (Test-Path $IconPath) { $packArgs.IconPath = $IconPath }
    & $Helper @packArgs
    $artifacts += $winSetup
}

if (-not [string]::IsNullOrWhiteSpace($LinuxStageDir) -and (Test-Path $LinuxStageDir)) {
    $debOut = Join-Path $OutDir "haven-diffusion_${cleanVer}_amd64.deb"
    $tarOut = Join-Path $OutDir "haven-diffusion-v${cleanVer}-linux-x64.tar.gz"
    & $Helper -Target deb -ManifestPath $Manifest -InputDir $LinuxStageDir -OutputPath $debOut -Version $cleanVer -Arch amd64 -InspectAfterBuild
    & $Helper -Target targz -ManifestPath $Manifest -InputDir $LinuxStageDir -OutputPath $tarOut -Version $cleanVer -TarRoot "haven-diffusion-$cleanVer"
    $artifacts += @($debOut, $tarOut)
}

if ($artifacts.Count -gt 0) {
    $sums = foreach ($a in $artifacts) {
        $h = (Get-FileHash -Path $a -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $(Split-Path -Leaf $a)"
    }
    Set-Content -Path (Join-Path $OutDir "SHA256SUMS.txt") -Value $sums -Encoding ASCII
}

Write-Host "[haven-diffusion] BarrerPack build complete -> $OutDir" -ForegroundColor Green
