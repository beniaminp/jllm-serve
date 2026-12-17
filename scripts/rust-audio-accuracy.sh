#!/usr/bin/env bash
# D8 media parity harness: the Rust audio / Whisper stack against the committed transformers/whisper/PyTorch
# fixtures (AudioTest, tiny-whisper, whisper-tiny numpy/Java references, transcriber Java 21 traces).
#
# Runs:
#   1. the cargo tests of the committed references (audio, audio_speech, audio_api, whisper_cpu, transcriber,
#      media_parity) with their documented tolerances (log-mel < 5e-5, tiny Whisper < 2e-4, transcriber exact);
#   2. the Rust `audio_bench` example on the tiny-whisper checkpoint with a synthetic tone (smoke of the example path;
#      the example replaces AudioBench while the CLI wiring is in progress);
#   3. the Rust `audio_transcribe_dir` example on a directory of clips (twice, deterministic output);
#   4. when transformers + the LibriSpeech dataset helpers are installed and JLLM_WHISPER_DIR points to a Whisper
#      checkpoint, scripts/audio-accuracy.py --rust (word error rate against transformers; needs ffmpeg too);
#   5. when whisper-cli and WHISPER_GGML_DIR/ggml-<size>.bin exist, a whisper.cpp transcription smoke on the same clip
#      (the tiny random Whisper fixture has no ggml conversion, so this needs a real ggml model).
#
# usage: scripts/rust-audio-accuracy.sh
# Environment: JLLM_WHISPER_DIR, WHISPER_GGML_DIR, REF_PYTHON, JLLM_WAVTOKENIZER.
# Exits non-zero if an executed check fails; missing external tools/models are skipped with a clear message.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUST="$ROOT/rust"
CARGO="${CARGO:-cargo}"
export PATH="$HOME/.cargo/bin:$PATH"
REF_PYTHON="${REF_PYTHON:-python3}"

PASS=0
FAIL=0
SKIP=0
run_case() {
  local name="$1"
  shift
  echo "== $name"
  if "$@"; then
    echo "PASS $name"
    PASS=$((PASS + 1))
  else
    echo "FAIL $name"
    FAIL=$((FAIL + 1))
  fi
}
skip_case() {
  echo "SKIP $1: $2"
  SKIP=$((SKIP + 1))
}

echo "building the Rust audio examples (release)..."
if ! (cd "$RUST" && "$CARGO" build --release -p jllm-media --example audio_bench --example audio_transcribe_dir); then
  echo "FAIL: cargo build --release -p jllm-media --examples audio_*" >&2
  exit 1
fi

for t in audio audio_speech audio_api whisper_cpu transcriber media_parity; do
  run_case "cargo test --test $t" bash -c "cd '$RUST' && '$CARGO' test -p jllm-media --test $t"
done

TINY_WHISPER="$ROOT/src/test/resources/audio/tiny-whisper"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ ! -f "$TINY_WHISPER/config.json" ] || [ ! -f "$TINY_WHISPER/tokenizer.json" ]; then
  skip_case "audio_bench tiny-whisper" "src/test/resources/audio/tiny-whisper is not in this checkout"
  skip_case "audio_transcribe_dir tiny-whisper" "src/test/resources/audio/tiny-whisper is not in this checkout"
else
  # A 1 s 16 kHz PCM16 tone plus a short chirp, written with the Python standard library only.
  "$REF_PYTHON" -I - "$TMP/tone.wav" <<'PY'
import math, struct, sys, wave
n = 16000
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    frames = bytearray()
    for i in range(n):
        t = i / 16000.0
        v = 0.3 * math.sin(2 * math.pi * 440 * t) + 0.1 * math.sin(2 * math.pi * 880 * t)
        frames += struct.pack('<h', int(max(-1.0, min(1.0, v)) * 32767))
    w.writeframes(bytes(frames))
PY
  run_case "audio_bench stt tiny-whisper cpu" "$RUST/target/release/examples/audio_bench" stt "$TINY_WHISPER" "$TMP/tone.wav" cpu auto 1
  mkdir -p "$TMP/clips"
  cp "$TMP/tone.wav" "$TMP/clips/clip00.wav"
  run_case "audio_transcribe_dir tiny-whisper cpu (run 1)" "$RUST/target/release/examples/audio_transcribe_dir" "$TINY_WHISPER" "$TMP/clips" "$TMP/out1.json" cpu en
  run_case "audio_transcribe_dir tiny-whisper cpu (run 2)" "$RUST/target/release/examples/audio_transcribe_dir" "$TINY_WHISPER" "$TMP/clips" "$TMP/out2.json" cpu en
  if ! cmp -s "$TMP/out1.json" "$TMP/out2.json"; then
    echo "FAIL audio_transcribe_dir determinism: the two runs wrote different JSON" >&2
    FAIL=$((FAIL + 1))
  fi
fi

# ---- transformers accuracy on LibriSpeech (scripts/audio-accuracy.py --rust)
if "$REF_PYTHON" -I -c 'import torch, transformers, soundfile, numpy, pyarrow, scipy' >/dev/null 2>&1; then
  if [ -n "${JLLM_WHISPER_DIR:-}" ] && [ -d "$JLLM_WHISPER_DIR" ]; then
    run_case "transformers WER (audio-accuracy.py --rust)" "$REF_PYTHON" -I "$ROOT/scripts/audio-accuracy.py" --rust "$JLLM_WHISPER_DIR" "$TMP/accuracy"
  else
    skip_case "transformers WER" "set JLLM_WHISPER_DIR to a Whisper checkpoint (e.g. models/openai_whisper-base) to run LibriSpeech WER"
  fi
else
  skip_case "transformers WER" "torch/transformers/soundfile/pyarrow/scipy not installed in $REF_PYTHON (committed tiny-whisper references were checked by cargo test)"
fi

# ---- whisper.cpp comparison
if command -v whisper-cli >/dev/null 2>&1; then
  GGML_DIR="${WHISPER_GGML_DIR:-}"
  MODEL=""
  for d in "$GGML_DIR" "$ROOT/models" "$ROOT/rust/fixtures/cache"; do
    [ -n "$d" ] || continue
    for m in tiny base small; do
      if [ -f "$d/ggml-$m.bin" ]; then
        MODEL="$d/ggml-$m.bin"
        break 2
      fi
    done
  done
  if [ -n "$MODEL" ] && [ -f "$TMP/tone.wav" ]; then
    echo "== whisper.cpp $(basename "$MODEL") on the synthetic clip"
    if command -v whisper-cli >/dev/null 2>&1; then
      # only checks that whisper.cpp runs on the same audio; WER comparison needs speech (see audio-accuracy.py)
      if whisper-cli -m "$MODEL" -f "$TMP/tone.wav" -l en -nt >"$TMP/whisper-cpp.txt" 2>"$TMP/whisper-cpp.err"; then
        echo "PASS whisper.cpp smoke ($(wc -c < "$TMP/whisper-cpp.txt" | tr -d ' ') bytes of text)"
        PASS=$((PASS + 1))
      else
        echo "FAIL whisper.cpp smoke: $(tail -1 "$TMP/whisper-cpp.err")" >&2
        FAIL=$((FAIL + 1))
      fi
      skip_case "whisper.cpp WER vs Rust" "the synthetic tone is not speech; set JLLM_WHISPER_DIR and use scripts/audio-accuracy.py with real clips for WER parity"
    fi
  else
    skip_case "whisper.cpp" "whisper-cli is installed, but no ggml-{tiny,base,small}.bin was found (set WHISPER_GGML_DIR to the whisper.cpp models folder)"
  fi
else
  skip_case "whisper.cpp" "whisper-cli not on PATH (committed tiny-whisper / AudioTest references were checked by cargo test)"
fi

if [ -z "${JLLM_WAVTOKENIZER:-}" ] && [ ! -f "$ROOT/models/ggml-org_WavTokenizer/WavTokenizer-Large-75-F16.gguf" ]; then
  skip_case "WavTokenizer codec (PyTorch reference)" "WavTokenizer-Large-75-F16.gguf not found (set JLLM_WAVTOKENIZER); the cargo test skips it too"
fi

echo
echo "rust-audio-accuracy: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ]
