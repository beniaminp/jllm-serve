#!/bin/bash
# Rust-mode counterpart of scripts/audio-bench.sh (no JVM): the same loop over the local models under models/ using
# crates/jllm-media/examples/audio_bench. Missing model folders or the WavTokenizer GGUF are skipped with a message.
#
#   scripts/audio-bench.sh --rust <speech.wav> [--stt "..."] [--cpu-models "..."] [--tts "..."] [--ggml-dir DIR]
#                           [--text "..."] [--reps 3]
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  echo "usage: audio-bench.sh --rust <speech.wav> [options]" >&2
  exit 2
fi
AUDIO="$1"
shift
STT="tiny base small"
CPU_MODELS="tiny base small"
TTS="OuteAI/OuteTTS-0.3-500M"
GGML=""
TEXT="Speech synthesis is the artificial production of human speech. A computer system used for this purpose is called a speech synthesizer."
REPS=3
while [ $# -gt 0 ]; do
  case "$1" in
    --stt) STT="$2"; shift 2 ;;
    --cpu-models) CPU_MODELS="$2"; shift 2 ;;
    --tts) TTS="$2"; shift 2 ;;
    --ggml-dir) GGML="$2"; shift 2 ;;
    --text) TEXT="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
cargo build --release -q --manifest-path rust/Cargo.toml -p jllm-media --example audio_bench
BENCH="$PWD/rust/target/release/examples/audio_bench"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

if [ "$(uname)" = Darwin ]; then
  echo "machine: $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, $(sw_vers -productVersion)"
else
  echo "machine: $(uname -m), $(uname -s)"
fi
for m in $STT; do
  dir="models/openai_whisper-$m"
  [ -d "$dir" ] || { echo "(no $dir, skipped)"; continue; }
  echo; echo "== whisper-$m"
  case " $CPU_MODELS " in *" $m "*) "$BENCH" stt "$dir" "$AUDIO" cpu auto "$REPS" 2>&1 | grep -v WARNING || true ;; esac
  "$BENCH" stt "$dir" "$AUDIO" metal off "$REPS" 2>&1 | grep -v WARNING || true
  "$BENCH" stt "$dir" "$AUDIO" metal on "$REPS" 2>&1 | grep -v WARNING || true
  if [ -n "$GGML" ] && command -v whisper-cli >/dev/null && [ -f "$GGML/ggml-$m.bin" ]; then
    dur=$(python3 -c "import wave,sys; w=wave.open(sys.argv[1]); print(w.getnframes()/w.getframerate())" "$AUDIO")
    for mode in "" "-ng"; do
      for rep in $(seq 1 "$REPS"); do
        whisper-cli -m "$GGML/ggml-$m.bin" -f "$AUDIO" -l auto $mode -nt > "$OUT/cpp.out" 2> "$OUT/cpp.err" || true
        t=$(grep -o 'total time = *[0-9.]* ms' "$OUT/cpp.err" | tail -1 | grep -o '[0-9.]* ms' | grep -o '[0-9.]*' || true)
        l=$(grep -o 'load time = *[0-9.]* ms' "$OUT/cpp.err" | tail -1 | grep -o '[0-9.]* ms' | grep -o '[0-9.]*' || true)
        echo "  whisper.cpp ${mode:-(GPU)}${mode:+(CPU)} run $rep: total ${t:-?} ms, of it loading ${l:-?} ms, for $dur s of audio: real-time factor" \
             "$(echo "${t:-0} ${l:-0} $dur" | awk '{printf "%.3f", ($1-$2)/1000/$3}')"
      done
    done
  fi
done
for t in $TTS; do
  dir="models/$(echo "$t" | tr '/' '_')"
  [ -d "$dir" ] || { echo "(no $dir, skipped)"; continue; }
  echo; echo "== $t"
  "$BENCH" tts "$dir" "$TEXT" en_male_1 "$REPS" 2>&1 | grep -v WARNING | grep -v "^Metal\|^Backend\|^Speculative\|^Mapped\|^native\|^int8" || true
  "$BENCH" tts "$dir" "$TEXT" en_male_1 "$REPS" --audio.tts.quant=q4 2>&1 | grep -v WARNING | grep "real-time\|loaded\|load " | sed 's/^/  (q4) /' || true
done
codec=models/ggml-org_WavTokenizer/WavTokenizer-Large-75-F16.gguf
if [ -f "$codec" ]; then
  echo; echo "== WavTokenizer decoder (CPU)"
  "$BENCH" codec "$codec" 750 "$REPS" 2>&1 | grep -v WARNING || true
else
  echo "(no $codec, WavTokenizer decoder skipped)"
fi
