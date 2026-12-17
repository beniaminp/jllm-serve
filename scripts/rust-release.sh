#!/bin/sh
# Builds release binaries of the Rust jllm CLI and web console (crate jllm-cli, binaries `jllm` and `jllm-console`)
# for this machine or a named target, stripped by Cargo (CARGO_PROFILE_RELEASE_STRIP=symbols) and copied to the output
# directory with a SHA-256 file for each.
#
#   scripts/rust-release.sh                         host target (here: aarch64-apple-darwin)
#   scripts/rust-release.sh --target x86_64-unknown-linux-gnu
#   scripts/rust-release.sh --all                   the three release targets of rust/docs/38-release.md
#   scripts/rust-release.sh --out dist --no-strip --target aarch64-apple-darwin
#
# Targets: x86_64-unknown-linux-gnu (Linux x86-64), aarch64-unknown-linux-gnu (Linux arm64),
#          aarch64-apple-darwin (macOS arm64).
# Only installed Rust targets are attempted; a foreign target also needs a linker/toolchain (for example
# aarch64-linux-gnu-gcc, zig cc via cargo-zigbuild, or osxcross on Linux). The Docker image (Dockerfile.rust) builds
# Linux x86-64 and arm64 with Rust inside the buildx target platform instead of a host cross toolchain.
# Output: <out>/jllm-<target>, <out>/jllm-<target>.sha256, <out>/jllm-console-<target> and `<out>/jllm-console-<target>.sha256`
# (default out: rust/target/dist).
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST=""
TARGETS=""
OUT=""
STRIP="${CARGO_PROFILE_RELEASE_STRIP:-symbols}"
ALL=""
usage() {
  sed -n '2,18p' "$0"
}
while [ $# -gt 0 ]; do
  case "$1" in
    --target)
      [ $# -ge 2 ] || { echo "rust-release: --target needs a triple" >&2; exit 2; }
      TARGETS="$TARGETS $2"; shift 2 ;;
    --target=*)
      TARGETS="$TARGETS ${1#*=}"; shift ;;
    --all)
      ALL=1; shift ;;
    --out)
      [ $# -ge 2 ] || { echo "rust-release: --out needs a directory" >&2; exit 2; }
      OUT="$2"; shift 2 ;;
    --out=*)
      OUT="${1#*=}"; shift ;;
    --no-strip)
      STRIP=""; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "rust-release: unknown option $1" >&2; exit 2 ;;
  esac
done
command -v cargo >/dev/null 2>&1 || { echo "rust-release: cargo is not on PATH (add ~/.cargo/bin)" >&2; exit 1; }
command -v rustc >/dev/null 2>&1 || { echo "rust-release: rustc is not on PATH (add ~/.cargo/bin)" >&2; exit 1; }
HOST="$(rustc -vV | sed -n 's/^host: //p')"
[ -n "$HOST" ] || { echo "rust-release: cannot ask rustc for its host triple" >&2; exit 1; }
if [ -n "$ALL" ]; then
  TARGETS="$TARGETS x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu aarch64-apple-darwin"
fi
[ -n "$TARGETS" ] || TARGETS="$HOST"
OUT="${OUT:-$ROOT/rust/target/dist}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/rust/Cargo.toml" | head -1)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/rust/target}"
case "$TARGET_DIR" in /*) ;; *) TARGET_DIR="$ROOT/rust/$TARGET_DIR" ;; esac

status=0
for t in $TARGETS; do
  if [ "$t" != "$HOST" ] && command -v rustup >/dev/null 2>&1; then
    if ! rustup target list --installed 2>/dev/null | grep -qx "$t"; then
      echo "rust-release: target $t is not installed (installed: $(rustup target list --installed 2>/dev/null | tr '\n' ' '));" >&2
      echo "  run 'rustup target add $t', supply a linker for $t, or build the Docker image with scripts/docker-build-rust.sh" >&2
      status=1
      continue
    fi
  fi
  echo "rust-release: building jllm $VERSION for $t (strip=${STRIP:-none})..." >&2
  if [ "$t" = "$HOST" ]; then
    if [ -n "$STRIP" ]; then
      (cd "$ROOT/rust" && CARGO_PROFILE_RELEASE_STRIP="$STRIP" cargo build --release --locked -p jllm-cli --bins)
    else
      (cd "$ROOT/rust" && env -u CARGO_PROFILE_RELEASE_STRIP cargo build --release --locked -p jllm-cli --bins)
    fi
    built_dir="$TARGET_DIR/release"
  else
    if [ -n "$STRIP" ]; then
      (cd "$ROOT/rust" && CARGO_PROFILE_RELEASE_STRIP="$STRIP" cargo build --release --locked -p jllm-cli --bins --target "$t")
    else
      (cd "$ROOT/rust" && env -u CARGO_PROFILE_RELEASE_STRIP cargo build --release --locked -p jllm-cli --bins --target "$t")
    fi
    built_dir="$TARGET_DIR/$t/release"
  fi
  for name in jllm jllm-console; do
    built="$built_dir/$name"
    if [ ! -f "$built" ]; then
      echo "rust-release: cargo succeeded but $built is missing" >&2
      status=1
      continue
    fi
    dest="$OUT/$name-$t"
    cp "$built" "$dest"
    chmod 0755 "$dest"
    hash="$(shasum -a 256 "$dest" 2>/dev/null | awk '{print $1}')"
    [ -n "$hash" ] || hash="$(sha256sum "$dest" | awk '{print $1}')"
    printf '%s  %s\n' "$hash" "$name-$t" > "$dest.sha256"
    size="$(wc -c < "$dest" | tr -d ' ')"
    echo "rust-release: wrote $dest ($size bytes, sha256 $hash)"
  done
done
exit "$status"
