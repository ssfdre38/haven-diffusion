# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Haven Diffusion Windows x64 1-Line Installer (Studio Server + CLI + Start Menu + PATH)
# Usage:
#   irm https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.ps1 | iex
#   .\install.ps1 -Version v0.7.0 -BindHost 127.0.0.1 -Port 1234 -ModelsDir "D:\models"

param(
  [string]$Version = "latest",
  [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Haven Diffusion"),
  [Alias("Ip")][string]$BindHost = "",
  [int]$Port = 0,
  [string]$ModelsDir = "",
  [switch]$NoPath,
  [switch]$NoShortcuts,
  [switch]$Launch,
  [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$Repo = "ssfdre38/haven-diffusion"

function Remove-FromUserPath([string]$Dir) {
  $cur = [Environment]::GetEnvironmentVariable("Path", "User")
  if ([string]::IsNullOrWhiteSpace($cur)) { return }
  $parts = $cur.Split(';', [StringSplitOptions]::RemoveEmptyEntries) | Where-Object {
    $_.TrimEnd('\') -ine $Dir.TrimEnd('\')
  }
  [Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")
}

function Add-ToUserPath([string]$Dir) {
  $cur = [Environment]::GetEnvironmentVariable("Path", "User")
  $parts = if ([string]::IsNullOrWhiteSpace($cur)) { @() } else { $cur.Split(';', [StringSplitOptions]::RemoveEmptyEntries) }
  if ($parts | Where-Object { $_.TrimEnd('\') -ieq $Dir.TrimEnd('\') }) { return }
  [Environment]::SetEnvironmentVariable("Path", (($parts + $Dir) -join ';'), "User")
}

$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Haven Diffusion"

if ($Uninstall) {
  Write-Host "[Haven Diffusion] Uninstalling from $InstallDir..."
  Remove-FromUserPath $InstallDir
  if (Test-Path $StartMenuDir) { Remove-Item $StartMenuDir -Recurse -Force }
  if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
  Write-Host "[Haven Diffusion] Uninstalled cleanly (your models and gallery under $env:USERPROFILE\HavenDiffusion were preserved)."
  exit 0
}

$HasOverride = (-not [string]::IsNullOrWhiteSpace($BindHost)) -or ($Port -ne 0) -or (-not [string]::IsNullOrWhiteSpace($ModelsDir))
$EffectiveHost = if ([string]::IsNullOrWhiteSpace($BindHost)) { "127.0.0.1" } else { $BindHost.Trim() }
$EffectivePort = if ($Port -ne 0) { $Port } else { 1234 }
$EffectiveModels = if ([string]::IsNullOrWhiteSpace($ModelsDir)) { Join-Path $env:USERPROFILE "HavenDiffusion\models" } else { $ModelsDir.Trim() }

if ($EffectivePort -lt 1 -or $EffectivePort -gt 65535) {
  throw "Port must be between 1 and 65535 (got $EffectivePort)."
}

if ($Version -eq "latest") {
  Write-Host "[Haven Diffusion] Resolving latest GitHub release..."
  $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "Haven-Diffusion-Installer" }
  $Version = $rel.tag_name
  if ([string]::IsNullOrWhiteSpace($Version)) {
    throw "Could not determine latest release tag. Pass -Version v0.7.0 explicitly."
  }
}

$Asset = "HavenDiffusion-$Version-win-x64.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("havendiff_install_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $ZipPath = Join-Path $TmpDir $Asset
  $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "[Haven Diffusion] Downloading $Asset and SHA256SUMS.txt..."
  Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath -UseBasicParsing
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing

  Write-Host "[Haven Diffusion] Verifying SHA-256 checksum..."
  $expectedLine = (Get-Content $SumsPath) | Where-Object { $_ -match "\s+$([Regex]::Escape($Asset))$" } | Select-Object -First 1
  if (-not $expectedLine) { throw "Checksum entry for $Asset not found in SHA256SUMS.txt." }
  $expectedHash = ($expectedLine.Trim() -split '\s+')[0].ToLowerInvariant()
  $actualHash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actualHash -ne $expectedHash) {
    throw "SHA-256 mismatch for $Asset! Expected $expectedHash, got $actualHash."
  }

  Write-Host "[Haven Diffusion] Installing into $InstallDir..."
  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

  New-Item -ItemType Directory -Path $EffectiveModels -Force | Out-Null
  New-Item -ItemType Directory -Path (Join-Path $env:USERPROFILE "HavenDiffusion\loras") -Force | Out-Null
  New-Item -ItemType Directory -Path (Join-Path $env:USERPROFILE "HavenDiffusion\gallery") -Force | Out-Null

  if (-not $NoPath) { Add-ToUserPath $InstallDir }

  if (-not $NoShortcuts) {
    New-Item -ItemType Directory -Path $StartMenuDir -Force | Out-Null
    $wsh = New-Object -ComObject WScript.Shell
    $ico = Join-Path $InstallDir "haven-diffusion.ico"

    $sc1 = $wsh.CreateShortcut((Join-Path $StartMenuDir "Haven Diffusion Studio.lnk"))
    $sc1.TargetPath = Join-Path $InstallDir "haven-diff-server.exe"
    $sc1.Arguments = "--open"
    $sc1.WorkingDirectory = $InstallDir
    if (Test-Path $ico) { $sc1.IconLocation = $ico }
    $sc1.Description = "Launch Haven Diffusion Studio (Embedded WebUI + OpenAI HTTP/SSE Server)"
    $sc1.Save()

    $sc2 = $wsh.CreateShortcut((Join-Path $StartMenuDir "Haven Diffusion Models Folder.lnk"))
    $sc2.TargetPath = $EffectiveModels
    $sc2.Description = "Drop SD1.5, SDXL, Flux.1, or DiffusionForge .safetensors/.gguf checkpoints here"
    $sc2.Save()
  }

  $ConfigDir = Join-Path $env:LOCALAPPDATA "HavenDiffusion"
  $ConfigPath = Join-Path $ConfigDir "server.json"
  if ($HasOverride -or (-not (Test-Path $ConfigPath))) {
    New-Item -ItemType Directory -Path $ConfigDir -Force | Out-Null
    $cfgObj = [ordered]@{
      host        = $EffectiveHost
      port        = $EffectivePort
      models_dir  = $EffectiveModels
      loras_dir   = (Join-Path $env:USERPROFILE "HavenDiffusion\loras")
      gallery_dir = (Join-Path $env:USERPROFILE "HavenDiffusion\gallery")
    }
    $json = ($cfgObj | ConvertTo-Json -Depth 4) + "`n"
    [System.IO.File]::WriteAllText($ConfigPath, $json, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[Haven Diffusion] Saved server config -> $ConfigPath ($EffectiveHost`:$EffectivePort)"
  }

  Write-Host ""
  & (Join-Path $InstallDir "haven-diff-server.exe") --version
  Write-Host ""
  Write-Host "Installed! Launch 'Haven Diffusion Studio' from the Start Menu, or run:"
  Write-Host "  haven-diff-server --open"
  Write-Host "Drop .safetensors or .gguf checkpoints into: $EffectiveModels"

  if ($Launch) {
    Start-Process -FilePath (Join-Path $InstallDir "haven-diff-server.exe") -ArgumentList "--open"
  }
}
finally {
  Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
