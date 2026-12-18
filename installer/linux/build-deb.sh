#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Builds a native Debian/Ubuntu .deb package for Haven Diffusion.
# Usage: ./installer/linux/build-deb.sh <version> <build_dir> <out_dir> [arch]

set -euo pipefail

VERSION="${1:?Usage: build-deb.sh <version> <build_dir> <out_dir> [arch]}"
BUILD_DIR="${2:?Missing build_dir}"
OUT_DIR="${3:?Missing out_dir}"
DEB_ARCH="${4:-amd64}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PKG_ROOT="$(mktemp -d)"
trap 'rm -rf "$PKG_ROOT"' EXIT

mkdir -p \
  "${PKG_ROOT}/DEBIAN" \
  "${PKG_ROOT}/usr/bin" \
  "${PKG_ROOT}/usr/share/applications" \
  "${PKG_ROOT}/usr/share/icons/hicolor/scalable/apps" \
  "${PKG_ROOT}/usr/lib/systemd/user" \
  "${PKG_ROOT}/usr/share/doc/haven-diffusion"

install -m 0755 "${BUILD_DIR}/haven-diff-server" "${PKG_ROOT}/usr/bin/haven-diff-server"
install -m 0755 "${BUILD_DIR}/haven-diff-cli" "${PKG_ROOT}/usr/bin/haven-diff-cli"
install -m 0755 "${REPO_ROOT}/installer/linux/haven-diffusion-studio" "${PKG_ROOT}/usr/bin/haven-diffusion-studio"
install -m 0644 "${REPO_ROOT}/installer/linux/haven-diffusion.desktop" "${PKG_ROOT}/usr/share/applications/haven-diffusion.desktop"
install -m 0644 "${REPO_ROOT}/assets/haven-diffusion.svg" "${PKG_ROOT}/usr/share/icons/hicolor/scalable/apps/haven-diffusion.svg"
install -m 0644 "${REPO_ROOT}/installer/haven-diffusion.service" "${PKG_ROOT}/usr/lib/systemd/user/haven-diffusion.service"

for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  install -m 0644 "${REPO_ROOT}/${doc}" "${PKG_ROOT}/usr/share/doc/haven-diffusion/${doc}"
done

INSTALLED_KB="$(du -sk "${PKG_ROOT}/usr" | awk '{print $1}')"

cat > "${PKG_ROOT}/DEBIAN/control" <<EOF
Package: haven-diffusion
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6, libstdc++6, libgomp1
Recommends: xdg-utils, curl
Maintainer: Daniel Elliott <daniel@barrersoftware.com>
Homepage: https://grey-liquid.com/haven-diffusion.html
Description: Clean-Room ISO C++20 Diffusion Inference Engine & Studio WebUI
 Zero-dependency sovereign ISO C++20 diffusion engine and embedded
 Obsidian+Ember Studio supporting SD 1.5, SDXL, Flux.1 + T5-XXL,
 DiffusionForge HavenBundles, live Multi-LoRA, HAVENMEM v2 recall,
 and OpenAI-compatible HTTP/SSE serving.
 Multi-licensed under GNU AGPLv3, Commercial, and Resell Commercial.
EOF

cat > "${PKG_ROOT}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postinst"

mkdir -p "$OUT_DIR"
DEB_FILE="${OUT_DIR}/haven-diffusion_${VERSION}_${DEB_ARCH}.deb"
dpkg-deb --root-owner-group --build "$PKG_ROOT" "$DEB_FILE"
echo "[Haven Diffusion] Built Debian/Ubuntu package: ${DEB_FILE}"
