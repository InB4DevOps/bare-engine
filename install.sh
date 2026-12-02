#!/usr/bin/env bash
set -euo pipefail

VERSION="${BARE_VERSION:-v0.4.0}"
DEFAULT_URL="https://github.com/thefullctx/bare-engine/releases/download/${VERSION}/bare-${VERSION}-linux-aarch64-gb10.tar.gz"
LOCAL_TARBALL=""
PREFIX=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local)
      LOCAL_TARBALL="$2"
      shift 2
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: install.sh [--local <tarball.tar.gz>] [--prefix <bin_dir>]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" || "$ARCH" != "aarch64" ]]; then
  echo "error: BARE requires Linux aarch64 (NVIDIA GB10). Detected ${OS} ${ARCH}." >&2
  exit 1
fi

if ! ldconfig -p 2>/dev/null | grep -q "libcuda\.so\.1" && [[ ! -e /usr/lib/aarch64-linux-gnu/libcuda.so.1 ]]; then
  echo "error: libcuda.so.1 not found. Please install the NVIDIA CUDA driver." >&2
  exit 1
fi

if [[ -z "$PREFIX" ]]; then
  if [[ -w /usr/local/bin ]]; then
    PREFIX="/usr/local/bin"
  else
    PREFIX="${HOME}/.local/bin"
  fi
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ -n "$LOCAL_TARBALL" ]]; then
  TARBALL="$(cd "$(dirname "$LOCAL_TARBALL")" && pwd)/$(basename "$LOCAL_TARBALL")"
  SHA_FILE="${TARBALL}.sha256"
else
  URL="${BARE_RELEASE_URL:-$DEFAULT_URL}"
  TARBALL="${TMP_DIR}/bare.tar.gz"
  SHA_FILE="${TMP_DIR}/bare.tar.gz.sha256"
  echo "Downloading ${URL}..."
  curl -fL --progress-bar -o "$TARBALL" "$URL"
  curl -fsSL -o "$SHA_FILE" "${URL}.sha256" || true
fi

if [[ -f "$SHA_FILE" ]]; then
  EXPECTED="$(awk '{print $1}' "$SHA_FILE")"
  ACTUAL="$(sha256sum "$TARBALL" | awk '{print $1}')"
  if [[ "$EXPECTED" != "$ACTUAL" ]]; then
    echo "error: SHA256 mismatch (expected ${EXPECTED}, got ${ACTUAL})" >&2
    exit 1
  fi
  echo "SHA256 verified: ${ACTUAL}"
fi

tar -C "$TMP_DIR" -xzf "$TARBALL"
BIN_SRC="$(find "$TMP_DIR" -maxdepth 2 -type f -name bare | head -n 1)"
if [[ -z "$BIN_SRC" ]]; then
  echo "error: 'bare' binary not found in archive" >&2
  exit 1
fi

mkdir -p "$PREFIX"
install -m 0755 "$BIN_SRC" "${PREFIX}/bare"
echo "Installed bare to ${PREFIX}/bare"
if [[ ":${PATH}:" != *":${PREFIX}:"* ]]; then
  echo "Note: add ${PREFIX} to your PATH: export PATH=\"${PREFIX}:\$PATH\""
fi

"${PREFIX}/bare" diag
