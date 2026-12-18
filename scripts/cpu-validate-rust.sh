#!/bin/bash
# C8 CPU validation of the Rust port: correctness tests, the exactness gate, micro-benchmarks, throughput on
# Qwen3-0.6B (safetensors cache and GGUF when present), and optionally the same-machine Java baseline.
#
#   scripts/cpu-validate-rust.sh                 build, tests, exactness, micro-benchmarks, Rust + Java tables
#   scripts/cpu-validate-rust.sh --skip-build    reuse target/release binaries
#   scripts/cpu-validate-rust.sh --skip-java     no Java rows
#   scripts/cpu-validate-rust.sh --skip-micro    no native_cpu_bench / bench_attention rows
#   scripts/cpu-validate-rust.sh --quick         one bench round and skip micro-benchmarks
#
# Models: fixtures/cache/Qwen_Qwen3-0.6B (safetensors/quant cache; the loader converts it once to jllm-q4_0.bin) and
# fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf. Both are git-ignored; missing ones skip their rows. The Java
# baseline uses the main checkout's compiled classes and native library read-only
# (/Users/beniaminp/IdeaProjects/jllm-serve/target), with JAVA / JAVA_CLASSES / JAVA_NATIVE_LIB / JAVA_METAL_LIB
# overridable from the environment. All bench commands run under `nice -n 10` and print the load average, because
# the machine is usually shared; absolute tok/s are only meaningful with the load column.
set -euo pipefail
cd "$(dirname "$0")/../rust"
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
BUILD=1
JAVA_ON=1
MICRO=1
ROUNDS="${ROUNDS:-3}"
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-build) BUILD=""; shift ;;
    --skip-java) JAVA_ON=""; shift ;;
    --skip-micro) MICRO=""; shift ;;
    --quick) ROUNDS=1; MICRO=""; shift ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
NICE=""
command -v nice >/dev/null && NICE="nice -n 10"
JLLM="$NICE ./target/release/jllm"
load1() {
  if [ -r /proc/loadavg ]; then awk '{print $1}' /proc/loadavg
  elif command -v sysctl >/dev/null 2>&1; then sysctl -n vm.loadavg | awk '{print $2}'
  else uptime | sed 's/.*load averages*: *//' | awk '{print $1}'
  fi
}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

echo "machine: $(uname -m), $(sysctl -n machdep.cpu.brand_string 2>/dev/null || nproc 2>/dev/null || true), $(($(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824)) GB"
echo "load: $(uptime)"

if [ -n "$BUILD" ]; then
  echo "== build release"
  $NICE cargo build --release -p jllm-cli
  if [ -n "$MICRO" ]; then
    $NICE cargo build --release -p jllm-cpu --examples
  fi
fi

echo "== CPU kernel tests (cargo test -p jllm-cpu)"
$NICE cargo test -p jllm-cpu

MODEL_DIR="$PWD/fixtures/cache"
SAFETENSORS="$MODEL_DIR/Qwen_Qwen3-0.6B/model.safetensors"
CACHE_BIN="$MODEL_DIR/Qwen_Qwen3-0.6B/jllm-q4_0.bin"
GGUF="$MODEL_DIR/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf"
if [ -f "$SAFETENSORS" ] || [ -f "$CACHE_BIN" ]; then
  echo "== exactness gate (Qwen/Qwen3-0.6B, CPU, int8 activations off, greedy 40 tokens)"
  PROMPT="Write a haiku about Java and explain it in two sentences."
  EXPECT="${JLLM_EXACT_MD5:-79472f690f73bd28598d5d7fb5dee1a4}"
  $JLLM run --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu \
    --backend.cpu.int8-activations false --ctx 512 --prompt "$PROMPT" --temp 0 --max-tokens 40 > "$OUT/exact.log" 2>&1
  MD5=$(grep -v WARNING "$OUT/exact.log" | tail -2 | head -1 | md5 | awk '{print $NF}')
  TEXT=$(grep -v WARNING "$OUT/exact.log" | tail -2 | head -1)
  echo "| gate | md5 | expected |"
  echo "|---|---|---|"
  echo "| CPU, int8 activations off | $MD5 | $EXPECT |"
  echo "output: $TEXT"
  if [ "$MD5" != "$EXPECT" ]; then
    echo "EXACTNESS GATE FAILED: got $MD5, expected $EXPECT" >&2
    exit 1
  fi
  echo "exactness md5 OK: $MD5"
  echo "== cpu pinning smoke"
  $JLLM bench --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --cpu-pin auto --temp 0 \
    --bench.rounds 1 --bench.max-tokens 16 --engine.speculative off > "$OUT/pin.log" 2>&1 || true
  grep -E "CPU pinning:|Backend:|prefill .*decode" "$OUT/pin.log" | head -4 || true
else
  echo "SKIP exactness and model benches: no Qwen/Qwen3-0.6B cache in fixtures/cache"
fi

if [ -n "$MICRO" ]; then
  echo "== micro-benchmarks (native_cpu_bench: best/median us, 2048x1024, 10 threads, 20 rounds; load $(load1))"
  for t in Q4_0 Q8_0 Q4_0G Q8_0G Q4_1 Q5_1 Q6_K; do
    $NICE ./target/release/examples/native_cpu_bench "$t" 2048 1024 10 20 2>&1 | sed 's/^/  /' || true
  done
  echo "== micro-benchmarks (bench_attention: Qwen3-0.6B shape, ms per layer decode / 64-token prefill; load $(load1))"
  $NICE ./target/release/examples/bench_attention --threads "${THREADS:-10}" --ctx 1024,4096 --dtypes f32,f16,q8 --reps 5 2>&1 | sed 's/^/  /' || true
fi

median_field() { # file pre|dec
  local f="$1" col="$2"
  if [ "$col" = pre ]; then
    grep -o '([0-9.]* tok/s), decode' "$f" | grep -o '[0-9.]*' | sort -n \
      | awk '{a[NR]=$1} END {if (NR) printf "%.1f", a[int((NR+1)/2)]; else print "?"}'
  else
    grep -o 'decode [0-9]* tok in [0-9]* ms ([0-9.]* tok/s)' "$f" | grep -o '([0-9.]*' | tr -d '(' | sort -n \
      | awk '{a[NR]=$1} END {if (NR) printf "%.1f", a[int((NR+1)/2)]; else print "?"}'
  fi
}
bench_row() { # engine label model-args...
  local engine="$1" label="$2"; shift 2
  local load=$(load1)
  if $JLLM bench "$@" --temp 0 --bench.rounds "$ROUNDS" --engine.speculative off > "$OUT/bench.log" 2>&1; then
    local pre=$(median_field "$OUT/bench.log" pre) dec=$(median_field "$OUT/bench.log" dec)
    echo "| $label | $pre | $dec | $load |"
  else
    echo "| $label | failed | $(tail -1 "$OUT/bench.log") | $load |"
  fi
}
java_bench_row() { # label extra...
  local label="$1"; shift
  local load=$(load1)
  if $NICE "$JAVA" --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseParallelGC -Xmx4g \
      "$JAVA_NATIVE" "$JAVA_METAL" -cp "$JAVA_CP" org.robomiri.jllm.Main bench "$@" \
      --temp 0 --bench.rounds "$ROUNDS" --engine.speculative off > "$OUT/java.log" 2>&1; then
    local pre=$(median_field "$OUT/java.log" pre) dec=$(median_field "$OUT/java.log" dec)
    echo "| $label | $pre | $dec | $load |"
  else
    echo "| $label | failed | $(tail -1 "$OUT/java.log") | $load |"
  fi
}

if [ -f "$SAFETENSORS" ] || [ -f "$CACHE_BIN" ]; then
  echo "== Rust CPU throughput (Qwen3-0.6B Q4_0 cache, 413-token prompt, median of $ROUNDS rounds; load before table $(load1))"
  echo "| Rust CPU configuration | prefill tok/s | decode tok/s | load |"
  echo "|---|---|---|---|"
  bench_row rust "int8 activations, f32 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu
  bench_row rust "int8 activations, f16 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype f16
  bench_row rust "int8 activations, q8 KV (rotated keys)" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype q8
  bench_row rust "int8 activations, q4 KV (recent 128)" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype q4
  bench_row rust "float activations, f32 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.cpu.int8-activations false
  bench_row rust "float activations, f16 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype f16 --backend.cpu.int8-activations false
  if [ -f "$GGUF" ]; then
    echo "== Rust CPU throughput (Qwen3-0.6B Q4_0 GGUF in place; load before table $(load1))"
    echo "| Rust CPU configuration | prefill tok/s | decode tok/s | load |"
    echo "|---|---|---|---|"
    bench_row rust "GGUF Q4_0 int8 activations, f32 KV" --model "$GGUF" --backend cpu
    bench_row rust "GGUF Q4_0 float activations, f32 KV" --model "$GGUF" --backend cpu --backend.cpu.int8-activations false
  fi
fi

if [ -n "$JAVA_ON" ]; then
  JAVA="${JAVA:-/Users/beniaminp/.sdkman/candidates/java/26.0.2-amzn/bin/java}"
  JAVA_CP="${JAVA_CP:-/Users/beniaminp/IdeaProjects/jllm-serve/target/classes:/Users/beniaminp/IdeaProjects/jllm-serve/target/test-classes}"
  JAVA_NATIVE="-Djllm.cpu.nativeLib=${JAVA_NATIVE_LIB:-/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_cpu.dylib}"
  JAVA_METAL="-Djllm.metal.lib=${JAVA_METAL_LIB:-/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_metal.dylib}"
  JAVA_MAIN_CLASS="${JAVA_CP%%:*}/org/robomiri/jllm/Main.class"
  if [ -x "$JAVA" ] && [ -f "$JAVA_MAIN_CLASS" ] && [ -f "/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_cpu.dylib" ]; then
    if [ -f "$SAFETENSORS" ] || [ -f "$CACHE_BIN" ]; then
      echo "== Java CPU throughput baseline (same machine, compiled main classes read-only; load before table $(load1))"
      echo "| Java CPU configuration | prefill tok/s | decode tok/s | load |"
      echo "|---|---|---|---|"
      java_bench_row "int8 activations, f32 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu
      java_bench_row "int8 activations, f16 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype f16
      java_bench_row "int8 activations, q8 KV (rotated keys)" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype q8
      java_bench_row "int8 activations, q4 KV (recent 128)" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.kv-dtype q4
      java_bench_row "float activations, f32 KV" --model Qwen/Qwen3-0.6B --dir "$MODEL_DIR" --backend cpu --backend.cpu.int8-activations false
      if [ -f "$GGUF" ]; then
        java_bench_row "GGUF Q4_0 int8 activations, f32 KV" --model "$GGUF" --dir "$MODEL_DIR" --backend cpu
      fi
    fi
  else
    echo "SKIP Java baseline: $JAVA / main target classes / native library not found (set JAVA, JAVA_CP, JAVA_NATIVE_LIB)"
  fi
fi
echo "done (load: $(uptime))"
