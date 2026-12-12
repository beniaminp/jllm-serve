#!/usr/bin/env bash
# Regenerates rust/fixtures/golden/quant/ (golden quantizer output of the Java engine, for crates/jllm-formats) and checks the
# Java Ggml dequantizers against the Python oracle rows of fixtures/golden/dequant-extra/.
# Needs a JDK with the FFM API (Java 21 with --enable-preview works; Java 22+ needs no flag).
#   bash xtask/scripts/gen-quant-golden.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."                 # rust/
src="$root/../src/main/java"       # the Java engine
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
ver="$(javac -version 2>&1 | grep '^javac' | grep -o '[0-9]\+' | head -1)"
flags=(--release "$ver")
[ "$ver" -lt 22 ] && flags+=(--enable-preview)
javac "${flags[@]}" -d "$tmp" -sourcepath "$src" "$here/../java/GenQuantGolden.java" 2>&1 | grep -v -E '^(Note:|Picked up)' || true
run=(java)
[ "$ver" -lt 22 ] && run+=(--enable-preview)
"${run[@]}" -cp "$tmp" GenQuantGolden quant "$root/fixtures/golden/quant"
"${run[@]}" -cp "$tmp" GenQuantGolden check-dequant "$root/fixtures/golden/dequant-extra"
