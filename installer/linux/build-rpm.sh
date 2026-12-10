#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Builds a native Red Hat / Fedora / Rocky / AlmaLinux .rpm package via rpmbuild.
# Usage: ./installer/linux/build-rpm.sh <version> <build_dir> <out_dir> [arch]

set -euo pipefail

VERSION="${1:?Usage: build-rpm.sh <version> <build_dir> <out_dir> [arch]}"
BUILD_DIR="${2:?Missing build_dir}"
OUT_DIR="${3:?Missing out_dir}"
RPM_ARCH="${4:-x86_64}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TOPDIR="$(mktemp -d)"
trap 'rm -rf "$TOPDIR"' EXIT

mkdir -p "${TOPDIR}"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

cat > "${TOPDIR}/SPECS/haven-diffusion.spec" <<EOF
Name:           haven-diffusion
Version:        ${VERSION}
Release:        1%{?dist}
Summary:        Clean-Room ISO C++20 Diffusion Inference Engine & Studio WebUI
License:        AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
URL:            https://grey-liquid.com/haven-diffusion.html
Requires:       libstdc++, libgomp

%global debug_package %{nil}

%description
Zero-dependency sovereign ISO C++20 diffusion engine and embedded
Obsidian+Ember Studio by Barrer Software supporting SD 1.5, SDXL,
Flux.1 + T5-XXL, DiffusionForge HavenBundles, live Multi-LoRA,
HAVENMEM v2 recall, and OpenAI-compatible HTTP/SSE serving.

%install
mkdir -p %{buildroot}/usr/bin
mkdir -p %{buildroot}/usr/share/applications
mkdir -p %{buildroot}/usr/share/icons/hicolor/scalable/apps
mkdir -p %{buildroot}/usr/lib/systemd/user
mkdir -p %{buildroot}/usr/share/doc/haven-diffusion

install -m 0755 "${BUILD_DIR}/haven-diff-server" %{buildroot}/usr/bin/haven-diff-server
install -m 0755 "${BUILD_DIR}/haven-diff-cli" %{buildroot}/usr/bin/haven-diff-cli
install -m 0755 "${REPO_ROOT}/installer/linux/haven-diffusion-studio" %{buildroot}/usr/bin/haven-diffusion-studio
install -m 0644 "${REPO_ROOT}/installer/linux/haven-diffusion.desktop" %{buildroot}/usr/share/applications/haven-diffusion.desktop
install -m 0644 "${REPO_ROOT}/assets/haven-diffusion.svg" %{buildroot}/usr/share/icons/hicolor/scalable/apps/haven-diffusion.svg
install -m 0644 "${REPO_ROOT}/installer/haven-diffusion.service" %{buildroot}/usr/lib/systemd/user/haven-diffusion.service

for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  install -m 0644 "${REPO_ROOT}/\${doc}" %{buildroot}/usr/share/doc/haven-diffusion/\${doc}
done

%post
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi

%files
/usr/bin/haven-diff-server
/usr/bin/haven-diff-cli
/usr/bin/haven-diffusion-studio
/usr/share/applications/haven-diffusion.desktop
/usr/share/icons/hicolor/scalable/apps/haven-diffusion.svg
/usr/lib/systemd/user/haven-diffusion.service
%doc /usr/share/doc/haven-diffusion/*
EOF

rpmbuild --bb \
  --define "_topdir ${TOPDIR}" \
  --define "dist %{nil}" \
  --target "${RPM_ARCH}" \
  "${TOPDIR}/SPECS/haven-diffusion.spec"

mkdir -p "$OUT_DIR"
BUILT_RPM="$(find "${TOPDIR}/RPMS" -name '*.rpm' | head -n 1)"
if [ -z "$BUILT_RPM" ]; then
  echo "ERROR: rpmbuild did not emit an .rpm file" >&2
  exit 1
fi

DEST_RPM="${OUT_DIR}/haven-diffusion-${VERSION}-1.${RPM_ARCH}.rpm"
cp -f "$BUILT_RPM" "$DEST_RPM"
echo "[Haven Diffusion] Built Red Hat/Fedora/Rocky package: ${DEST_RPM}"
