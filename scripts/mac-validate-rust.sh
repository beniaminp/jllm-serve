#!/bin/bash
# X8 hardware validation of the Rust port on a real Mac (Apple Silicon Metal): correctness first, then the exactness
# md5 gate and Qwen3-0.6B throughput. The Java-side equivalent is scripts/mac-validate.sh (unchanged).
#
#   scripts/mac-validate-rust.sh                 everything below (cargo build --release first)
#   scripts/mac-validate-rust.sh --skip-build    reuse the existing target/release binaries
#   scripts/mac-validate-rust.sh --skip-bench    correctness + exactness only
#   scripts/mac-validate-rust.sh --skip-smoke    speed + exactness only (needs the models in fixtures/cache)
#
# Large model files are not committed: the script uses rust/fixtures/cache/Qwen_Qwen3-0.6B (a safetensors checkout
# with config.json/tokenizer.json/model.safetensors, converted by the loader to jllm-q4_0.bin) and, when present,
# rust/fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf. Missing models skip those rows with a message.
#
# Runs nice by default so another agent's compile is not starved; the load average is printed with the results.
set -euo pipefail
cd "$(dirname "$0")/../rust"
[ "$(uname)" = "Darwin" ] || { echo "run this on a Mac (Apple Silicon): it checks the real Metal GPU" >&2; exit 2; }
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
BUILD=1
SMOKE=1
BENCH=1
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-build) BUILD=""; shift ;;
    --skip-bench) BENCH=""; shift ;;
    --skip-smoke) SMOKE=""; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
NICE=""
command -v nice >/dev/null && NICE="nice -n 10"
JLLM="$NICE ./target/release/jllm"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

echo "machine: $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(sw_vers -productVersion)"
echo "load: $(uptime)"

if [ -n "$BUILD" ]; then
  echo "== build (release)"
  cargo build --release -p jllm-cli -p xtask
fi

if [ -n "$SMOKE" ]; then
  echo "== hardware kernel layouts (no GPU needed)"
  cargo test -p jllm-metal --test params

  echo "== hardware parity: dense GGUF formats, MLA/MoE, Mamba, hybrids, Qwen3-Next, MTP, caches, kernels"
  cargo test -p jllm-metal --test hardware_parity -- --test-threads=1 --nocapture

  echo "== hardware parity: dense decode/attention/replay kernels and all GGUF block formats"
  JLLM_METAL_TEST_DEVICE=hardware cargo test -p jllm-metal --test emu_kernels --test gguf_metal_check --test emu_vision -- --test-threads=1

  echo "== hardware parity: vision.metal, diffusion.metal and audio.metal"
  cargo test -p jllm-media --test vision_metal
  cargo test -p jllm-media --test diffusion metal_
  cargo test -p jllm-media --test whisper_metal

  echo "== GgufMetalReal port on the committed tiny GGUFs"
  for f in fixtures/golden/tiny/tiny-qwen3-q8_0.gguf fixtures/golden/tiny/tiny-qwen3-q4_0.gguf; do
    [ -f "$f" ] && $NICE ./target/release/xtask metal-real "$f"
  done
  if [ -f fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf ]; then
    $NICE ./target/release/xtask metal-real fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf
  fi
fi

MODEL_DIR="$PWD/fixtures/cache"
SAFETENSORS="$MODEL_DIR/Qwen_Qwen3-0.6B/model.safetensors"
GGUF="$MODEL_DIR/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf"

if [ -f "$SAFETENSORS" ]; then
  echo "== exactness gate (Qwen/Qwen3-0.6B, Q4_0 cache, greedy 40 tokens)"
  PROMPT="Write a haiku about Java and explain it in two sentences."
  EXPECT="${JLLM_EXACT_MD5:-79472f690f73bd28598d5d7fb5dee1a4}"
  md5_one() { # backend label
    local backend="$1" label="$2" log="$OUT/exact-$1.log"
    $JLLM run --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend "$backend" \
      --backend.cpu.int8-activations false --ctx 512 --prompt "$PROMPT" --temp 0 --max-tokens 40 > "$log" 2>&1
    local md5 text
    md5=$(grep -v WARNING "$log" | tail -2 | head -1 | md5)
    text=$(grep -v WARNING "$log" | tail -2 | head -1)
    echo "| $label | $md5 | $text |"
    LAST_MD5="$md5"
  }
  echo "| backend | md5 | output |"
  echo "|---|---|---|"
  md5_one cpu "CPU (int8 activations off)"
  CPU_MD5="$LAST_MD5"
  md5_one metal "Metal"
  METAL_MD5="$LAST_MD5"
  if [ "$CPU_MD5" != "$EXPECT" ] || [ "$METAL_MD5" != "$EXPECT" ]; then
    echo "EXACTNESS GATE FAILED: CPU $CPU_MD5, Metal $METAL_MD5, expected $EXPECT" >&2
    exit 1
  fi
  echo "exactness md5: CPU and Metal = $EXPECT"

  if [ -n "$BENCH" ]; then
    echo "== throughput (Qwen3-0.6B Q4_0, bench prompt, 3 rounds, median; load: $(uptime))"
    echo "| configuration | prefill tok/s | decode tok/s |"
    echo "|---|---|---|"
    median_field() { # file pattern-kind
      local f="$1" col="$2"
      if [ "$col" = pre ]; then
        grep -o '([0-9.]* tok/s), decode' "$f" | grep -o '[0-9.]*' | sort -n \
          | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]; else print "?"}'
      else
        grep -o 'decode [0-9]* tok in [0-9]* ms ([0-9.]* tok/s)' "$f" | grep -o '([0-9.]*' | tr -d '(' | sort -n \
          | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]; else print "?"}'
      fi
    }
    bench_row() { # label opts...
      local label="$1"; shift
      if $JLLM bench --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --temp 0 --bench.rounds 3 \
          --engine.speculative off "$@" > "$OUT/bench.log" 2>&1; then
        echo "| $label | $(median_field "$OUT/bench.log" pre) | $(median_field "$OUT/bench.log" dec) |"
      else
        echo "| $label | failed | $(tail -1 "$OUT/bench.log") |"
      fi
    }
    bench_row "Metal, defaults" --backend metal
    bench_row "Metal, f16 KV" --backend metal --backend.kv-dtype f16
    bench_row "Metal, q8 KV" --backend metal --backend.kv-dtype q8
    bench_row "CPU, int8 activations" --backend cpu
    bench_row "CPU, float activations" --backend cpu --backend.cpu.int8-activations false
    echo "load after bench: $(uptime)"
  fi
else
  echo "SKIP exactness and safetensors benchmark: $SAFETENSORS is not in fixtures/cache"
fi

if [ -f "$GGUF" ] && [ -n "$BENCH" ]; then
  echo "== throughput (Qwen3-0.6B Q4_0 GGUF in place)"
  $JLLM bench --model "$GGUF" --backend metal --temp 0 --bench.rounds 3 --engine.speculative off > "$OUT/gguf.log" 2>&1 || true
  grep -E 'prefill .*decode|Backend:' "$OUT/gguf.log" | tail -5 || true
fi
echo "done (load: $(uptime))"
