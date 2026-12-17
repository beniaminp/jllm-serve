#!/usr/bin/env bash
# Rust-mode architecture smoke (no JVM): the tiny-model family checks through cargo tests and xtask.
#
#   scripts/arch-smoke.sh --rust
#   METAL_EMU=1 scripts/arch-smoke.sh --rust    also runs the Metal emulator family and kernel tests
#
# 1. jllm-cpu family tests: dense families, MoE/MLA/paged (C6) and Mamba / hybrids / Qwen3-Next (C7) on the committed
#    tiny GGUF fixtures (missing fixtures skip with a message);
# 2. `xtask gguf-families-check`: generates the 31 tiny checkpoints of scripts/make-tiny-model.py, converts them with
#    the Rust hf-to-gguf converter and compares F32 / Q8_0 / dequantized GGUF logits against the safetensors weights on
#    the CPU backend;
# 3. Metal: the emulator family/kernel tests with METAL_EMU=1, or the hardware parity tests on a real Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
NICE=""
command -v nice >/dev/null && NICE="nice -n 10"

echo "== Rust architecture smoke (no JVM)"
echo "-- CPU family tests (tiny GGUF fixtures; missing fixtures skip)"
$NICE cargo test --manifest-path rust/Cargo.toml --release -q -p jllm-cpu \
  --test dense_families --test c6b --test c7 -- --test-threads=1

echo "-- GGUF families: safetensors -> hf-to-gguf -> CPU logits (all 31 tiny families)"
$NICE cargo run --manifest-path rust/Cargo.toml --release -q -p xtask -- gguf-families-check

if [ -n "${METAL_EMU:-}" ]; then
  EMU_LIB="$(./scripts/build-metal-emu.sh 2>/dev/null | tail -1)"
  case "$EMU_LIB" in /*) ;; *) EMU_LIB="$PWD/$EMU_LIB" ;; esac
  echo "-- Metal emulator tests ($EMU_LIB)"
  export JLLM_METAL_EMULATOR=1 JLLM_METAL_EMU_LIB="$EMU_LIB"
  $NICE cargo test --manifest-path rust/Cargo.toml --release -q -p jllm-metal \
    --test family_smoke --test gguf_metal_check -- --test-threads=1
elif [ "$(uname)" = Darwin ]; then
  echo "-- Metal hardware parity tests (Apple GPU)"
  $NICE cargo test --manifest-path rust/Cargo.toml --release -q -p jllm-metal \
    --test hardware_parity -- --test-threads=1
else
  echo "metal: skipped (set METAL_EMU=1 to run the CPU emulator; not macOS otherwise)"
fi
echo "rust arch smoke passed"
