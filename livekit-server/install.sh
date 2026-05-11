#!/usr/bin/env bash
#
# Install (or locate) the livekit-server binary, with a minimum version check.
#
# We require >= 1.11.0 because the frontend's @livekit/protocol@1.41.0 emits
# a `roomConfig.agents[].metadata` field that older servers reject as
# `proto: unknown field "metadata"`.
#
# Strategy:
#   - On macOS, install/upgrade via Homebrew (formula: `livekit`, binary:
#     `livekit-server`).
#   - On Linux, download the latest official tarball from GitHub releases
#     into ./bin/livekit-server.

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

mkdir -p bin

MIN_VERSION="1.11.0"

# Compare two semver-ish version strings: returns 0 if $1 >= $2.
version_ge() {
  [ "$1" = "$2" ] && return 0
  local IFS=.
  # shellcheck disable=SC2206
  local a=($1) b=($2)
  for i in 0 1 2; do
    local av=${a[i]:-0} bv=${b[i]:-0}
    if [ "$av" -gt "$bv" ]; then return 0; fi
    if [ "$av" -lt "$bv" ]; then return 1; fi
  done
  return 0
}

current_version() {
  local bin="$1"
  "$bin" --version 2>/dev/null | head -n1 | awk '{print $NF}'
}

OS=$(uname -s | tr '[:upper:]' '[:lower:]')

# 1. Already vendored locally?
if [ -x "./bin/livekit-server" ]; then
  v=$(current_version ./bin/livekit-server || echo "")
  if [ -n "$v" ] && version_ge "$v" "$MIN_VERSION"; then
    echo "livekit-server $v already vendored at $DIR/bin/livekit-server"
    exit 0
  fi
  echo "Vendored livekit-server is $v (< $MIN_VERSION); replacing."
  rm -f ./bin/livekit-server
fi

# 2. Already on PATH and recent enough?
if command -v livekit-server >/dev/null 2>&1; then
  PATH_BIN="$(command -v livekit-server)"
  v=$(current_version "$PATH_BIN" || echo "")
  if [ -n "$v" ] && version_ge "$v" "$MIN_VERSION"; then
    echo "livekit-server $v on PATH at $PATH_BIN — using as-is."
    exit 0
  fi
  echo "livekit-server on PATH is $v (< $MIN_VERSION); attempting upgrade."
fi

# 3. macOS: install/upgrade via brew (formula is `livekit`).
if [ "$OS" = "darwin" ]; then
  if ! command -v brew >/dev/null 2>&1; then
    cat >&2 <<EOF
livekit-server >= $MIN_VERSION is required.

On macOS, the easiest way to get it is via Homebrew:
    brew install livekit

Install Homebrew first (https://brew.sh), then re-run ./start.sh.
EOF
    exit 1
  fi

  if brew list --formula livekit >/dev/null 2>&1; then
    echo "Upgrading livekit (Homebrew)..."
    brew upgrade livekit || true
  else
    echo "Installing livekit (Homebrew)..."
    brew install livekit
  fi

  if command -v livekit-server >/dev/null 2>&1; then
    v=$(current_version "$(command -v livekit-server)" || echo "")
    if [ -n "$v" ] && version_ge "$v" "$MIN_VERSION"; then
      echo "livekit-server $v installed."
      exit 0
    fi
  fi
  echo "Failed to obtain livekit-server >= $MIN_VERSION via Homebrew." >&2
  exit 1
fi

# 4. Linux: vendor a binary into ./bin/.
if [ "$OS" = "linux" ]; then
  case "$(uname -m)" in
    x86_64|amd64) ARCH=amd64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    armv7l) ARCH=armv7 ;;
    *)
      echo "Unsupported Linux arch: $(uname -m)" >&2
      exit 1
      ;;
  esac

  echo "Looking up latest livekit release..."
  TAG=$(curl -fsSL "https://api.github.com/repos/livekit/livekit/releases/latest" \
    | grep -m1 '"tag_name"' \
    | cut -d'"' -f4)
  VER="${TAG#v}"
  if [ -z "$VER" ]; then
    echo "Could not determine latest livekit version" >&2
    exit 1
  fi
  if ! version_ge "$VER" "$MIN_VERSION"; then
    echo "Latest livekit release ($VER) is older than required minimum ($MIN_VERSION)." >&2
    exit 1
  fi

  URL="https://github.com/livekit/livekit/releases/download/${TAG}/livekit_${VER}_linux_${ARCH}.tar.gz"
  echo "Downloading $URL ..."
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  curl -fL "$URL" -o "$TMP/lk.tar.gz"
  tar -xzf "$TMP/lk.tar.gz" -C "$TMP"

  if [ ! -x "$TMP/livekit-server" ]; then
    echo "Tarball did not contain a livekit-server binary" >&2
    ls -la "$TMP" >&2
    exit 1
  fi

  mv "$TMP/livekit-server" "$DIR/bin/livekit-server"
  chmod +x "$DIR/bin/livekit-server"
  echo "Installed livekit-server $VER to $DIR/bin/livekit-server"
  exit 0
fi

echo "Unsupported OS: $OS" >&2
exit 1
