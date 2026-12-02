#!/usr/bin/env bash
set -euo pipefail

VERSION="${BARE_VERSION:-v0.4.0}"
DEFAULT_URL="https://github.com/thefullctx/bare-engine/releases/download/${VERSION}/bare-${VERSION}-linux-aarch64-gb10.tar.gz"
LOCAL_TARBALL=""
PREFIX=""
SKIP_CHECKSUM=0

usage() {
  cat <<USAGE
Usage: install.sh [--local <tarball.tar.gz>] [--prefix <bin_dir>] [--skip-checksum]

  --local <tarball>   Install from a local release tarball. Its checksum must sit next
                      to it as <tarball>.sha256.
  --prefix <bin_dir>  Install directory (default: /usr/local/bin if writable, else ~/.local/bin).
  --skip-checksum     Do NOT verify the tarball's SHA256. Deliberate opt-out only; by
                      default a missing, empty or mismatched .sha256 aborts the install.

Environment: BARE_VERSION (default ${VERSION}), BARE_RELEASE_URL (override the download URL).
USAGE
}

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
    --skip-checksum)
      SKIP_CHECKSUM=1
      shift
      ;;
    -h|--help)
      usage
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
  if [[ "$SKIP_CHECKSUM" -eq 0 ]]; then
    if ! curl -fsSL -o "$SHA_FILE" "${URL}.sha256"; then
      echo "error: could not download ${URL}.sha256; refusing to install an unverified tarball (use --skip-checksum to override)." >&2
      exit 1
    fi
  fi
fi

if [[ ! -f "$TARBALL" ]]; then
  echo "error: tarball not found: ${TARBALL}" >&2
  exit 1
fi

if [[ "$SKIP_CHECKSUM" -eq 1 ]]; then
  echo "WARNING: --skip-checksum given; installing ${TARBALL} WITHOUT SHA256 verification." >&2
else
  if [[ ! -s "$SHA_FILE" ]]; then
    echo "error: checksum file ${SHA_FILE} is missing or empty; refusing to install (use --skip-checksum to override)." >&2
    exit 1
  fi
  EXPECTED="$(awk 'NR==1 {print tolower($1)}' "$SHA_FILE")"
  if [[ ! "$EXPECTED" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: ${SHA_FILE} does not contain a SHA256 digest." >&2
    exit 1
  fi
  ACTUAL="$(sha256sum "$TARBALL" | awk '{print $1}')"
  if [[ "$EXPECTED" != "$ACTUAL" ]]; then
    echo "error: SHA256 mismatch for ${TARBALL} (expected ${EXPECTED}, got ${ACTUAL})" >&2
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
