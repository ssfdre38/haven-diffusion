# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Assembles installer\INSTALLER_LICENSE.txt for Inno Setup (HavenDiffusion.iss)
# from COMMERCIAL_LICENSE.md, RESELL_COMMERCIAL_LICENSE.md, and verbatim GNU AGPLv3 LICENSE.

param(
  [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$OutFile = (Join-Path $PSScriptRoot "INSTALLER_LICENSE.txt")
)

$ErrorActionPreference = "Stop"

function Read-NormalizedText([string]$Path) {
  if (-not (Test-Path $Path)) {
    throw "Required license source file not found: $Path"
  }
  $raw = [System.IO.File]::ReadAllText($Path, [System.Text.UTF8Encoding]::new($false))
  $raw = $raw -replace "`r`n", "`n" -replace "`r", "`n"
  return $raw.TrimEnd("`n")
}

$commercialText = Read-NormalizedText (Join-Path $RepoRoot "COMMERCIAL_LICENSE.md")
$resellText     = Read-NormalizedText (Join-Path $RepoRoot "RESELL_COMMERCIAL_LICENSE.md")
$agplText       = Read-NormalizedText (Join-Path $RepoRoot "LICENSE")

$preamble = @"
============================================================
Haven Diffusion - MULTI-LICENSING AGREEMENT (3 LICENSES)
Copyright (C) 2026 Daniel Elliott / Barrer Software.
SPDX: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
============================================================

Haven Diffusion is multi-licensed under THREE licenses. Depending
on how you use, embed, host, or redistribute this software,
one of the following applies:

  1. GNU AFFERO GENERAL PUBLIC LICENSE v3.0 (AGPLv3)
     FREE / OPEN SOURCE
     Free for personal, academic, research, and AGPLv3-
     compliant open-source use (including full Section 13
     network-interaction source disclosure).
     Full verbatim text: Section 3 below (file: LICENSE).

  2. COMMERCIAL LICENSE
     PROPRIETARY / ENTERPRISE / HOSTED SAAS
     Required for closed-source embedding (haven_diff_core /
     haven-diff-server / haven-diff-cli), proprietary SaaS /
     hosted APIs, or enterprise deployment without AGPLv3
     source disclosure.
     Full text: Section 1 below (file: COMMERCIAL_LICENSE.md).

  3. RESELL, MARKETPLACE & OEM COMMERCIAL LICENSE
     Required for commercial redistribution, paid or metered
     AI agent skill marketplaces, white-label multi-tenant
     platforms, or OEM bundles.
     Full text: Section 2 below
     (file: RESELL_COMMERCIAL_LICENSE.md).

YOUR OUTPUTS ARE 100% YOURS (ZERO COPYLEFT ON YOUR ARTWORK):
Images you generate or upscale, prompts you write, and model
checkpoints/LoRAs you supply when running Haven Diffusion belong
100% to you - even when using Haven Diffusion under GNU AGPLv3.

Commercial & Resell Licensing: sales@barrersoftware.com
Official Website             : https://grey-liquid.com/haven-diffusion.html
Official Repository          : https://github.com/ssfdre38/haven-diffusion

By accepting this agreement and installing Haven Diffusion without
a separate countersigned Commercial or Resell Commercial License
from Barrer Software, you accept and agree to comply with the
GNU Affero General Public License v3.0 (AGPLv3) set forth in
Section 3 below. All three license documents plus NOTICE are
also installed in the application directory.

============================================================
SECTION 1 - COMMERCIAL LICENSE (COMMERCIAL_LICENSE.md)
============================================================

$commercialText

============================================================
SECTION 2 - RESELL, MARKETPLACE & OEM COMMERCIAL LICENSE
            (RESELL_COMMERCIAL_LICENSE.md)
============================================================

$resellText

============================================================
SECTION 3 - GNU AFFERO GENERAL PUBLIC LICENSE v3.0 (VERBATIM)
============================================================

$agplText
"@

$crlf = ($preamble -replace "`r`n", "`n" -replace "`r", "`n") -replace "`n", "`r`n"
$crlf = $crlf + "`r`n"
$utf8Bom = New-Object System.Text.UTF8Encoding($true)
[System.IO.File]::WriteAllText($OutFile, $crlf, $utf8Bom)

Write-Host "[Haven Diffusion] Generated 3-license installer agreement: $OutFile ($($crlf.Length) chars)"
