#!/usr/bin/env bash
# Regenerates rust/fixtures/cpu/ (Java outputs of the CPU kernels, for crates/jllm-cpu): the activation quantizer, the int8
# and float row dots of every block type, and the fast-math / float kernels of VectorKernels.
# Needs a JDK 21+ (Java 21 runs it with --enable-preview and the incubating Vector API). The harness is compiled in a
# temporary directory in the Java package of the kernels (GgufKernels is package-private).
#   bash xtask/scripts/gen-cpu-fixtures.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."                 # rust/
src="$root/../src/main/java"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
ver="$(javac -version 2>&1 | grep '^javac' | grep -o '[0-9]\+' | head -1)"
flags=(--release "$ver" --add-modules jdk.incubator.vector)
[ "$ver" -lt 22 ] && flags+=(--enable-preview)
javac "${flags[@]}" -d "$tmp" -sourcepath "$src" "$here/../java/GenCpuFixtures.java" 2>&1 | grep -E 'error' -A3 || true
run=(java --add-modules jdk.incubator.vector)
[ "$ver" -lt 22 ] && run+=(--enable-preview)
"${run[@]}" -cp "$tmp" org.robomiri.jllm.cpu.GenCpuFixtures "$root/fixtures/cpu"
