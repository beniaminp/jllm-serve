#!/bin/bash
# Profile-guided build of the Rust `jllm` binary (work package C8).
#
#   scripts/rust-pgo.sh [--install] [--clean] [--tool PATH]
#
# Builds an instrumented `jllm-cli` with `-Cprofile-generate`, trains it on the CPU backend with the real
# Qwen3-0.6B checkpoint (or the tiny Qwen3 GGUF when the cache is absent), merges the raw profiles with
# `llvm-profdata`, and rebuilds with `-Cprofile-use`. The final binary is written to `rust/target/pgo-release/release/jllm`;
# `--install` copies it over `rust/target/release/jllm`. The normal release profile (`lto = "thin"`,
# `codegen-units = 1`) is inherited unchanged; only the compiler flags differ.
#
# Environment: JLLM_CONFIG, PGO_DIR (default target/pgo-data), PGO_TRAIN_ROUNDS (default 2),
#              PGO_TRAIN_TOKENS (default 128), LLVM_PROFDATA (default: xcrun/llvm-profdata on PATH or Xcode's
#              toolchain), CARGO (default cargo).
set -euo pipefail
cd "$(dirname "$0")/../rust"
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
CARGO="${CARGO:-cargo}"
INSTALL=0
CLEAN=0
TOOL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --install) INSTALL=1; shift ;;
    --clean) CLEAN=1; shift ;;
    --tool) TOOL="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
PROF_DIR="${PGO_DIR:-target/pgo-data}"
PROF_DIR="$PWD/$PROF_DIR"
INSTR_TARGET="$PWD/target/pgo-instrumented"
FINAL_TARGET="$PWD/target/pgo-release"
if [ -z "$TOOL" ]; then
  TOOL="${LLVM_PROFDATA:-}"
fi
if [ -z "$TOOL" ]; then
  if command -v llvm-profdata >/dev/null 2>&1; then
    TOOL="$(command -v llvm-profdata)"
  elif command -v xcrun >/dev/null 2>&1 && xcrun --find llvm-profdata >/dev/null 2>&1; then
    TOOL="$(xcrun --find llvm-profdata)"
  elif [ -x "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-profdata" ]; then
    TOOL="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-profdata"
  elif [ -x "/Library/Developer/CommandLineTools/usr/bin/llvm-profdata" ]; then
    TOOL="/Library/Developer/CommandLineTools/usr/bin/llvm-profdata"
  fi
fi
if [ -z "$TOOL" ] || [ ! -x "$TOOL" ]; then
  echo "rust-pgo: llvm-profdata not found; install it with 'rustup component add llvm-tools-preview' or pass --tool PATH" >&2
  exit 1
fi
if [ "$CLEAN" = 1 ]; then
  rm -rf "$PROF_DIR" "$INSTR_TARGET" "$FINAL_TARGET"
fi
rm -rf "$PROF_DIR"
mkdir -p "$PROF_DIR"
echo "== rust-pgo: instrumented build (profile data: $PROF_DIR)"
CARGO_TARGET_DIR="$INSTR_TARGET" RUSTFLAGS="-Cprofile-generate=$PROF_DIR" \
  "$CARGO" build --release -p jllm-cli
TRAIN="$INSTR_TARGET/release/jllm"
ROUNDS="${PGO_TRAIN_ROUNDS:-2}"
TOKENS="${PGO_TRAIN_TOKENS:-128}"
MODEL_DIR="$PWD/fixtures/cache"
if [ -f "$MODEL_DIR/Qwen_Qwen3-0.6B/model.safetensors" ] || [ -f "$MODEL_DIR/Qwen_Qwen3-0.6B/jllm-q4_0.bin" ]; then
  echo "== rust-pgo: training on Qwen/Qwen3-0.6B (CPU int8, $ROUNDS rounds, $TOKENS tokens)"
  "$TRAIN" bench --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --temp 0 \
    --bench.rounds "$ROUNDS" --bench.max-tokens "$TOKENS" --engine.speculative off >/dev/null 2>&1
  if [ -f "$MODEL_DIR/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf" ]; then
    echo "== rust-pgo: training on the GGUF Q4_0 checkpoint"
    "$TRAIN" bench --model "$MODEL_DIR/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf" --backend cpu --temp 0 \
      --bench.rounds 1 --bench.max-tokens 64 --engine.speculative off >/dev/null 2>&1
  fi
elif [ -f "$PWD/fixtures/golden/tiny/tiny-qwen3-q8_0.gguf" ]; then
  echo "== rust-pgo: training on tiny-qwen3-q8_0.gguf (large model cache absent)"
  "$TRAIN" bench --model "$PWD/fixtures/golden/tiny/tiny-qwen3-q8_0.gguf" --backend cpu --temp 0 \
    --bench.rounds 2 --bench.max-tokens 32 --engine.speculative off >/dev/null 2>&1
else
  echo "rust-pgo: no model to train on (expected fixtures/cache/Qwen_Qwen3-0.6B or fixtures/golden/tiny/tiny-qwen3-q8_0.gguf)" >&2
  exit 1
fi
ls "$PROF_DIR"/*.profraw >/dev/null 2>&1 || { echo "rust-pgo: no .profraw files produced in $PROF_DIR" >&2; exit 1; }
MERGED="$PROF_DIR/merged.profdata"
"$TOOL" merge -o "$MERGED" "$PROF_DIR"/*.profraw
echo "== rust-pgo: profile-guided build (merged profile: $MERGED)"
CARGO_TARGET_DIR="$FINAL_TARGET" \
  RUSTFLAGS="-Cprofile-use=$MERGED -Cllvm-args=-pgo-warn-missing-function" \
  "$CARGO" build --release -p jllm-cli
BIN="$FINAL_TARGET/release/jllm"
ls -l "$BIN"
if [ "$INSTALL" = 1 ]; then
  cp "$BIN" "$PWD/target/release/jllm"
  echo "installed $PWD/target/release/jllm"
fi
echo "rust-pgo: done (binary: $BIN)"
