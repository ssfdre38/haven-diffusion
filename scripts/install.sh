#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
#
# Haven Diffusion Universal Installer for Ubuntu/Debian, Red Hat/Fedora/Rocky,
# Generic Linux, and macOS (Apple Silicon arm64 & Intel x64).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash -s -- --systemd
#   curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash -s -- --package

set -euo pipefail

REPO="ssfdre38/haven-diffusion"
VERSION="${HAVEN_DIFF_VERSION:-latest}"
SYSTEM_INSTALL=0
USE_NATIVE_PKG=0
ENABLE_SYSTEMD=0
BIND_HOST="127.0.0.1"
BIND_PORT="1234"
MODELS_DIR=""
CUSTOM_CFG=0
UNINSTALL=0

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\r'/}"
  s="${s//$'\n'/}"
  s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}

sha256_verify() {
  local file="$1"
  local sums="$2"
  local base
  base="$(basename "$file")"
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$(dirname "$file")" && grep "  ${base}$" "$sums" | sha256sum -c -)
  elif command -v shasum >/dev/null 2>&1; then
    (cd "$(dirname "$file")" && grep "  ${base}$" "$sums" | shasum -a 256 -c -)
  else
    echo "[Haven Diffusion] WARNING: Neither sha256sum nor shasum found; skipping checksum verification." >&2
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2:?Missing value for --version}"; shift 2 ;;
    --system) SYSTEM_INSTALL=1; shift ;;
    --package|--pkg|--deb|--rpm) USE_NATIVE_PKG=1; shift ;;
    --systemd) ENABLE_SYSTEMD=1; shift ;;
    --host|--ip) BIND_HOST="${2:?Missing value for $1}"; CUSTOM_CFG=1; shift 2 ;;
    --port) BIND_PORT="${2:?Missing value for --port}"; CUSTOM_CFG=1; shift 2 ;;
    --models-dir) MODELS_DIR="${2:?Missing value for --models-dir}"; CUSTOM_CFG=1; shift 2 ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help)
      cat <<'EOF'
Haven Diffusion Universal Linux & macOS Installer
Options:
  --version <tag>     Install a specific release tag (default: latest)
  --package           Install via native OS package (.deb on Ubuntu/Debian, .rpm on RHEL/Fedora, .pkg on macOS)
  --system            Install binaries to /usr/local instead of ~/.local (requires sudo/root)
  --systemd           Install & start user systemd service (Linux)
  --host|--ip <addr>  Bind IP saved to server.json (default: 127.0.0.1)
  --port <port>       Bind TCP port saved to server.json (default: 1234)
  --models-dir <dir>  Models directory saved to server.json (default: ~/HavenDiffusion/models)
  --uninstall         Remove installed binaries and optional user systemd unit
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$BIND_PORT" =~ ^[0-9]+$ ]] || [ "$BIND_PORT" -lt 1 ] || [ "$BIND_PORT" -gt 65535 ]; then
  echo "[Haven Diffusion] Invalid --port '${BIND_PORT}'. Expected 1-65535." >&2
  exit 2
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$SYSTEM_INSTALL" -eq 1 ]; then
  BIN_DIR="/usr/local/bin"
  SHARE_DIR="/usr/local/share/haven-diffusion"
else
  BIN_DIR="${HOME}/.local/bin"
  SHARE_DIR="${HOME}/.local/share/haven-diffusion/app"
fi

if [ "$UNINSTALL" -eq 1 ]; then
  echo "[Haven Diffusion] Uninstalling..."
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now haven-diffusion.service >/dev/null 2>&1 || true
  fi
  rm -f "${HOME}/.config/systemd/user/haven-diffusion.service"
  rm -f "${HOME}/.local/share/applications/haven-diffusion.desktop"
  rm -f "${BIN_DIR}/haven-diff-server" "${BIN_DIR}/haven-diff-cli" "${BIN_DIR}/haven-diffusion-studio"
  rm -rf "${SHARE_DIR}"
  echo "[Haven Diffusion] Removed binaries and launchers (models & gallery in ~/HavenDiffusion were preserved)."
  exit 0
fi

if [ "$VERSION" = "latest" ]; then
  echo "[Haven Diffusion] Resolving latest GitHub release..."
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "[Haven Diffusion] Could not resolve latest release tag. Pass --version v0.7.0 explicitly." >&2
    exit 1
  fi
fi

VER_NUM="${VERSION#v}"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

# Optional native OS package installation (.deb / .rpm / .pkg)
if [ "$USE_NATIVE_PKG" -eq 1 ]; then
  if [ "$OS" = "Linux" ] && [ "$ARCH" = "x86_64" ]; then
    if command -v apt-get >/dev/null 2>&1 || command -v dpkg >/dev/null 2>&1; then
      ASSET="haven-diffusion_${VER_NUM}_amd64.deb"
      echo "[Haven Diffusion] Downloading Debian/Ubuntu package ${ASSET}..."
      curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
      sha256_verify "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt"
      if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get install -y "${TMP_DIR}/${ASSET}"
      else
        sudo dpkg -i "${TMP_DIR}/${ASSET}"
      fi
      echo "[Haven Diffusion] Installed via .deb! Launch 'Haven Diffusion Studio' from your app menu or run: haven-diffusion-studio"
      exit 0
    elif command -v dnf >/dev/null 2>&1 || command -v yum >/dev/null 2>&1 || command -v rpm >/dev/null 2>&1; then
      ASSET="haven-diffusion-${VER_NUM}-1.x86_64.rpm"
      echo "[Haven Diffusion] Downloading Red Hat/Fedora/Rocky package ${ASSET}..."
      curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
      sha256_verify "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt"
      if command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y "${TMP_DIR}/${ASSET}"
      elif command -v yum >/dev/null 2>&1; then
        sudo yum localinstall -y "${TMP_DIR}/${ASSET}"
      else
        sudo rpm -Uvh "${TMP_DIR}/${ASSET}"
      fi
      echo "[Haven Diffusion] Installed via .rpm! Launch 'Haven Diffusion Studio' from your app menu or run: haven-diffusion-studio"
      exit 0
    fi
  elif [ "$OS" = "Darwin" ]; then
    MAC_ARCH="arm64"
    [ "$ARCH" = "x86_64" ] && MAC_ARCH="x64"
    ASSET="HavenDiffusion-${VERSION}-macos-${MAC_ARCH}.pkg"
    echo "[Haven Diffusion] Downloading macOS installer ${ASSET}..."
    curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
    sha256_verify "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt"
    sudo installer -pkg "${TMP_DIR}/${ASSET}" -target /
    echo "[Haven Diffusion] Installed /Applications/Haven Diffusion Studio.app and CLI binaries in /usr/local/bin!"
    exit 0
  fi
fi

# Portable user/system archive install (Linux x86_64 & macOS arm64/x64)
if [ "$OS" = "Linux" ] && [ "$ARCH" = "x86_64" ]; then
  ASSET="HavenDiffusion-${VERSION}-linux-x64.tar.gz"
  EXTRACTED_NAME="HavenDiffusion-${VERSION}-linux-x64"
elif [ "$OS" = "Darwin" ]; then
  MAC_ARCH="arm64"
  [ "$ARCH" = "x86_64" ] && MAC_ARCH="x64"
  ASSET="HavenDiffusion-${VERSION}-macos-${MAC_ARCH}.tar.gz"
  EXTRACTED_NAME="HavenDiffusion-${VERSION}-macos-${MAC_ARCH}"
else
  echo "[Haven Diffusion] Unsupported prebuilt platform (${OS} ${ARCH}). Build from source with CMake >= 3.20 & C++20:" >&2
  echo "  git clone https://github.com/${REPO}.git && cd haven-diffusion && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build" >&2
  exit 1
fi

echo "[Haven Diffusion] Downloading ${ASSET}..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
sha256_verify "${TMP_DIR}/${ASSET}" "${TMP_DIR}/SHA256SUMS.txt"

echo "[Haven Diffusion] Installing into ${SHARE_DIR}..."
mkdir -p "$BIN_DIR" "$SHARE_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
EXTRACTED="${TMP_DIR}/${EXTRACTED_NAME}"

for bin in haven-diff-server haven-diff-cli haven-diffusion-studio; do
  if [ -f "${EXTRACTED}/${bin}" ]; then
    cp -f "${EXTRACTED}/${bin}" "${SHARE_DIR}/${bin}"
    chmod +x "${SHARE_DIR}/${bin}"
    ln -sf "${SHARE_DIR}/${bin}" "${BIN_DIR}/${bin}"
  fi
done
[ -f "${EXTRACTED}/libomp.dylib" ] && cp -f "${EXTRACTED}/libomp.dylib" "${SHARE_DIR}/libomp.dylib"
for doc in README.md LICENSE NOTICE COMMERCIAL_LICENSE.md RESELL_COMMERCIAL_LICENSE.md; do
  [ -f "${EXTRACTED}/${doc}" ] && cp -f "${EXTRACTED}/${doc}" "${SHARE_DIR}/${doc}"
done

# Desktop icon & menu entry on Linux user installs
if [ "$OS" = "Linux" ] && [ -f "${EXTRACTED}/haven-diffusion.svg" ]; then
  ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
  APP_DIR="${HOME}/.local/share/applications"
  mkdir -p "$ICON_DIR" "$APP_DIR"
  cp -f "${EXTRACTED}/haven-diffusion.svg" "${ICON_DIR}/haven-diffusion.svg"
  cat > "${APP_DIR}/haven-diffusion.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Haven Diffusion Studio
GenericName=AI Diffusion Studio
Comment=Clean-Room ISO C++20 Diffusion Engine & Embedded Studio WebUI
Exec=${BIN_DIR}/haven-diffusion-studio
Icon=haven-diffusion
Terminal=false
Categories=Graphics;Art;Development;
StartupNotify=true
EOF
fi

mkdir -p "${HOME}/HavenDiffusion/models" "${HOME}/HavenDiffusion/loras" "${HOME}/HavenDiffusion/gallery"
[ -z "$MODELS_DIR" ] && MODELS_DIR="${HOME}/HavenDiffusion/models"

if [ "$OS" = "Darwin" ]; then
  CONF_DIR="${HOME}/Library/Application Support/HavenDiffusion"
else
  CONF_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/haven-diffusion"
fi

if [ "$CUSTOM_CFG" -eq 1 ] || [ "$ENABLE_SYSTEMD" -eq 1 ] || [ ! -f "${CONF_DIR}/server.json" ]; then
  mkdir -p "$CONF_DIR"
  cat > "${CONF_DIR}/server.json" <<EOF
{
  "host": "$(json_escape "$BIND_HOST")",
  "port": ${BIND_PORT},
  "models_dir": "$(json_escape "$MODELS_DIR")",
  "loras_dir": "$(json_escape "${HOME}/HavenDiffusion/loras")",
  "gallery_dir": "$(json_escape "${HOME}/HavenDiffusion/gallery")"
}
EOF
  echo "[Haven Diffusion] Saved config -> ${CONF_DIR}/server.json (${BIND_HOST}:${BIND_PORT})"
fi

if [ "$ENABLE_SYSTEMD" -eq 1 ] && [ "$OS" = "Linux" ]; then
  UNIT_DIR="${HOME}/.config/systemd/user"
  mkdir -p "$CONF_DIR" "$UNIT_DIR"
  {
    echo "HAVEN_DIFF_HOST=${BIND_HOST}"
    echo "HAVEN_DIFF_PORT=${BIND_PORT}"
    echo "HAVEN_DIFF_MODELS_DIR=${MODELS_DIR}"
  } > "${CONF_DIR}/env"
  cat > "${UNIT_DIR}/haven-diffusion.service" <<EOF
[Unit]
Description=Haven Diffusion Clean-Room ISO C++20 Studio & OpenAI HTTP/SSE Server
Documentation=https://github.com/${REPO}
After=network-online.target

[Service]
Type=simple
EnvironmentFile=-${CONF_DIR}/env
ExecStart=${BIN_DIR}/haven-diff-server
Restart=on-failure
RestartSec=3
NoNewPrivileges=true

[Install]
WantedBy=default.target
EOF
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now haven-diffusion.service
    echo "[Haven Diffusion] systemd user service started on http://${BIND_HOST}:${BIND_PORT}/"
  fi
fi

echo ""
"${BIN_DIR}/haven-diff-server" --version
case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    echo ""
    echo "NOTE: Add ${BIN_DIR} to your PATH:"
    echo "  export PATH=\"${BIN_DIR}:\$PATH\"" ;;
esac
echo ""
echo "Installed! Drop .safetensors or .gguf checkpoints into: ${MODELS_DIR}"
echo "Launch Haven Diffusion Studio anytime with:"
echo "  haven-diffusion-studio      # Starts server & opens browser automatically"
echo "  haven-diff-server --open    # Run in foreground & open browser"
