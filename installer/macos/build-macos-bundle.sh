#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Builds macOS Haven Diffusion Studio.app + drag-to-Applications .dmg + .pkg + .tar.gz
# Usage: ./installer/macos/build-macos-bundle.sh <version> <build_dir> <out_dir> <arch>

set -euo pipefail

VERSION="${1:?Usage: build-macos-bundle.sh <version> <build_dir> <out_dir> <arch>}"
BUILD_DIR="${2:?Missing build_dir}"
OUT_DIR="${3:?Missing out_dir}"
MAC_ARCH="${4:?Missing arch (arm64 or x64)}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

mkdir -p "$OUT_DIR"

APP_NAME="Haven Diffusion Studio.app"
APP_DIR="${WORK_DIR}/app_stage/${APP_NAME}"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources" "${APP_DIR}/Contents/Frameworks"

cp -f "${BUILD_DIR}/haven-diff-server" "${APP_DIR}/Contents/MacOS/haven-diff-server"
cp -f "${BUILD_DIR}/haven-diff-cli" "${APP_DIR}/Contents/MacOS/haven-diff-cli"
chmod +x "${APP_DIR}/Contents/MacOS/haven-diff-server" "${APP_DIR}/Contents/MacOS/haven-diff-cli"

# If linked against Homebrew libomp.dylib, vendor it inside the app bundle and rewrite rpath
for bin in "${APP_DIR}/Contents/MacOS/haven-diff-server" "${APP_DIR}/Contents/MacOS/haven-diff-cli"; do
  OMP_DYLIB="$(otool -L "$bin" | awk '/libomp\.dylib/{print $1}' | head -n 1 || true)"
  if [ -n "$OMP_DYLIB" ] && [ -f "$OMP_DYLIB" ]; then
    cp -f "$OMP_DYLIB" "${APP_DIR}/Contents/MacOS/libomp.dylib"
    chmod 0644 "${APP_DIR}/Contents/MacOS/libomp.dylib"
    install_name_tool -change "$OMP_DYLIB" "@executable_path/libomp.dylib" "$bin"
  fi
done

for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  cp -f "${REPO_ROOT}/${doc}" "${APP_DIR}/Contents/Resources/${doc}"
done

# Generate macOS .icns from assets/haven-diffusion.svg (using rsvg-convert/qlmanage/python fallback)
ICON_PNG="${WORK_DIR}/icon_1024.png"
if command -v rsvg-convert >/dev/null 2>&1; then
  rsvg-convert -w 1024 -h 1024 "${REPO_ROOT}/assets/haven-diffusion.svg" -o "$ICON_PNG"
elif command -v qlmanage >/dev/null 2>&1; then
  qlmanage -t -s 1024 -o "$WORK_DIR" "${REPO_ROOT}/assets/haven-diffusion.svg" >/dev/null 2>&1 || true
  [ -f "${WORK_DIR}/haven-diffusion.svg.png" ] && mv "${WORK_DIR}/haven-diffusion.svg.png" "$ICON_PNG"
fi

if [ -f "$ICON_PNG" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  ICONSET="${WORK_DIR}/HavenDiffusion.iconset"
  mkdir -p "$ICONSET"
  for sz in 16 32 128 256 512; do
    sips -z "$sz" "$sz" "$ICON_PNG" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -z "$sz2" "$sz2" "$ICON_PNG" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "${APP_DIR}/Contents/Resources/HavenDiffusion.icns" || true
fi

cat > "${APP_DIR}/Contents/MacOS/haven-diffusion-studio" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
HOST="${HAVEN_DIFF_HOST:-127.0.0.1}"
PORT="${HAVEN_DIFF_PORT:-1234}"
CFG_FILE="${HOME}/Library/Application Support/HavenDiffusion/server.json"
if [ -f "$CFG_FILE" ]; then
  CFG_HOST="$(sed -n 's/.*"host"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$CFG_FILE" | head -n 1 || true)"
  CFG_PORT="$(sed -n 's/.*"port"[[:space:]]*:[[:space:]]*\([0-9]*\).*/\1/p' "$CFG_FILE" | head -n 1 || true)"
  [ -n "$CFG_HOST" ] && HOST="$CFG_HOST"
  [ -n "$CFG_PORT" ] && PORT="$CFG_PORT"
fi
OPEN_HOST="$HOST"
[ "$OPEN_HOST" = "0.0.0.0" ] && OPEN_HOST="127.0.0.1"
URL="http://${OPEN_HOST}:${PORT}/"

if curl -fsS --max-time 1 "http://${OPEN_HOST}:${PORT}/health" >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

mkdir -p "${HOME}/HavenDiffusion"
nohup "${SELF_DIR}/haven-diff-server" --open >"${HOME}/HavenDiffusion/studio.log" 2>&1 &
EOF
chmod +x "${APP_DIR}/Contents/MacOS/haven-diffusion-studio"

cat > "${APP_DIR}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Haven Diffusion Studio</string>
  <key>CFBundleExecutable</key>
  <string>haven-diffusion-studio</string>
  <key>CFBundleIconFile</key>
  <string>HavenDiffusion.icns</string>
  <key>CFBundleIdentifier</key>
  <string>com.barrersoftware.haven-diffusion</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Haven Diffusion Studio</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSHumanReadableCopyright</key>
  <string>Copyright (C) 2026 Daniel Elliott / Barrer Software. AGPLv3 | Commercial | Resell.</string>
</dict>
</plist>
EOF

# Ad-hoc sign so Apple Silicon Gatekeeper allows local execution smoothly
codesign --force --deep --sign - "${APP_DIR}" >/dev/null 2>&1 || true

# 1. Drag-to-Applications .dmg
DMG_SRC="${WORK_DIR}/dmg_root"
mkdir -p "$DMG_SRC"
cp -R "${APP_DIR}" "${DMG_SRC}/"
ln -s /Applications "${DMG_SRC}/Applications"
for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  cp -f "${REPO_ROOT}/${doc}" "${DMG_SRC}/${doc}"
done
DMG_PATH="${OUT_DIR}/HavenDiffusion-v${VERSION}-macos-${MAC_ARCH}.dmg"
hdiutil create -volname "Haven Diffusion v${VERSION}" -srcfolder "$DMG_SRC" -ov -format UDZO "$DMG_PATH"

# 2. Native .pkg Installer (installs /Applications/Haven Diffusion Studio.app + /usr/local/bin CLI symlinks)
PKG_ROOT="${WORK_DIR}/pkg_root"
PKG_SCRIPTS="${WORK_DIR}/pkg_scripts"
mkdir -p "${PKG_ROOT}/Applications" "${PKG_SCRIPTS}"
cp -R "${APP_DIR}" "${PKG_ROOT}/Applications/"

cat > "${PKG_SCRIPTS}/postinstall" <<'EOF'
#!/bin/sh
set -e
mkdir -p /usr/local/bin
ln -sf "/Applications/Haven Diffusion Studio.app/Contents/MacOS/haven-diff-server" /usr/local/bin/haven-diff-server
ln -sf "/Applications/Haven Diffusion Studio.app/Contents/MacOS/haven-diff-cli" /usr/local/bin/haven-diff-cli
ln -sf "/Applications/Haven Diffusion Studio.app/Contents/MacOS/haven-diffusion-studio" /usr/local/bin/haven-diffusion-studio
exit 0
EOF
chmod 0755 "${PKG_SCRIPTS}/postinstall"

PKG_PATH="${OUT_DIR}/HavenDiffusion-v${VERSION}-macos-${MAC_ARCH}.pkg"
pkgbuild \
  --root "${PKG_ROOT}" \
  --scripts "${PKG_SCRIPTS}" \
  --identifier "com.barrersoftware.haven-diffusion" \
  --version "${VERSION}" \
  --install-location "/" \
  "${PKG_PATH}"

# 3. Portable CLI/Server .tar.gz
TAR_STAGE="${WORK_DIR}/HavenDiffusion-v${VERSION}-macos-${MAC_ARCH}"
mkdir -p "${TAR_STAGE}"
cp -f "${APP_DIR}/Contents/MacOS/haven-diff-server" "${TAR_STAGE}/"
cp -f "${APP_DIR}/Contents/MacOS/haven-diff-cli" "${TAR_STAGE}/"
[ -f "${APP_DIR}/Contents/MacOS/libomp.dylib" ] && cp -f "${APP_DIR}/Contents/MacOS/libomp.dylib" "${TAR_STAGE}/"
cp -f "${REPO_ROOT}/installer/linux/haven-diffusion-studio" "${TAR_STAGE}/haven-diffusion-studio"
chmod +x "${TAR_STAGE}/haven-diffusion-studio"
for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  cp -f "${REPO_ROOT}/${doc}" "${TAR_STAGE}/${doc}"
done
TAR_PATH="${OUT_DIR}/HavenDiffusion-v${VERSION}-macos-${MAC_ARCH}.tar.gz"
tar -C "${WORK_DIR}" -czf "${TAR_PATH}" "HavenDiffusion-v${VERSION}-macos-${MAC_ARCH}"

echo "[Haven Diffusion] Built macOS (${MAC_ARCH}) packages:"
ls -lh "$DMG_PATH" "$PKG_PATH" "$TAR_PATH"
