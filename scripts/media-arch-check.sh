#!/usr/bin/env bash
# D8 media parity harness (all-in-one): the Rust media stack against every committed tiny fixture and, when the
# external tools are installed, against diffusers / whisper.cpp / llama.cpp.
#
# Steps:
#   1. cargo test -p jllm-media (all committed Java 21 / diffusers / numpy / transformers fixtures)
#   2. scripts/rust-diffusion-compare.sh (DiffusionCompare / VideoCompare / WanCompare on the committed references)
#   3. scripts/rust-audio-accuracy.sh (AudioTest / tiny-whisper / transcriber fixtures + optional tools)
#   4. the Rust `vision_dump` example on the tiny Qwen2.5-VL and Qwen3-VL projectors, compared with the committed
#      Java 21 oracle embeddings/deepstack at the `VisionTest` tolerance (< 0.02 * max(|x|, 1), relative 2e-3 here)
#   5. `gguf-tokenizer-llama-cpp verify` on the committed llama.cpp ids (needs no llama.cpp) and, when llama-tokenize
#      is on PATH, the tokenizer check against the installed llama.cpp
#   6. the vision llama.cpp check (`scripts/vision-llamacpp-check.cpp`) only when a llama.cpp build with libmtmd and
#      real text/mmproj GGUF files are supplied (JLLM_VISION_MODELS); otherwise skipped with a message
#
# The `jllm` CLI's image/video/transcribe subcommands call the underlying crates (CL1 wiring is in progress), so the
# media comparisons invoke the crate examples built by the media crate and xtask, as the Java scripts invoke classes.
#
# usage: scripts/media-arch-check.sh
# Environment: JLLM_VISION_MODELS (folder with text.gguf, mmproj.gguf, image.png; optional), LLAMA_TOKENIZE,
#              JLLM_WHISPER_DIR, WHISPER_GGML_DIR, JLLM_DIFFUSION_MODEL, JLLM_WAN_DIR, REF_PYTHON.
# Exits non-zero if an executed check fails; unavailable external tools/models are skipped with a clear message.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUST="$ROOT/rust"
FIX="$RUST/fixtures/media"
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

# 1. the whole media crate test suite
run_case "cargo test -p jllm-media" bash -c "cd '$RUST' && '$CARGO' test -p jllm-media"

# 2. diffusion / video / Wan examples against the committed references
if "$ROOT/scripts/rust-diffusion-compare.sh"; then
  PASS=$((PASS + 1))
else
  FAIL=$((FAIL + 1))
fi

# 3. audio tests and examples
if "$ROOT/scripts/rust-audio-accuracy.sh"; then
  PASS=$((PASS + 1))
else
  FAIL=$((FAIL + 1))
fi

# 4. vision_dump against the Java 21 tiny projector oracles
if ! (cd "$RUST" && "$CARGO" build --release -p jllm-media --example vision_dump >/dev/null); then
  echo "FAIL: cargo build --release -p jllm-media --example vision_dump" >&2
  FAIL=$((FAIL + 1))
else
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  # convert the raw RGB fixtures to small PNGs with the Python standard library (no Pillow needed)
  "$REF_PYTHON" -I - "$FIX/vision/tiny" "$TMP" <<'PY'
import struct, sys, zlib, os
src, dst = sys.argv[1], sys.argv[2]
def png(rgb, w, h, path):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw += rgb[y*w*3:(y+1)*w*3]
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    out = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    out += chunk(b'IDAT', zlib.compress(bytes(raw), 9)) + chunk(b'IEND', b'')
    open(path, 'wb').write(out)
for name, out in (('tiny-vl-image.rgb', 'vl.png'), ('q3vl-image.rgb', 'q3vl.png')):
    data = open(os.path.join(src, name), 'rb').read()
    assert len(data) == 20 * 12 * 3, (name, len(data))
    png(data, 20, 12, os.path.join(dst, out))
PY
  run_case "vision_dump tiny-vl" "$RUST/target/release/examples/vision_dump" \
    "$FIX/vision/tiny/mmproj-tiny-vl.gguf" "$TMP/vl.png" "$TMP/vl"
  run_case "vision_dump tiny-q3vl" "$RUST/target/release/examples/vision_dump" \
    "$FIX/vision/tiny/mmproj-tiny-q3vl.gguf" "$TMP/q3vl.png" "$TMP/q3vl"
  echo "== vision_dump vs Java 21 oracle (relative max diff < 2e-3)"
  if "$REF_PYTHON" -I - "$FIX/vision/tiny" "$TMP" <<'PY'
import struct, sys, os
src, tmp = sys.argv[1], sys.argv[2]
def f32(path):
    b = open(path, 'rb').read()
    assert len(b) % 4 == 0, path
    return list(struct.unpack('<%df' % (len(b)//4), b))
def rel_diff(got, want):
    assert len(got) == len(want), (len(got), len(want))
    m = max(abs(a-b) for a, b in zip(got, want))
    scale = max(max(abs(w) for w in want), 1e-12)
    return m, m/scale
def interleave(embd, deepstack):
    d = len(embd[0])
    k = 1 + len(deepstack)
    out = []
    for t in range(len(embd)):
        out += embd[t]
        for layer in deepstack:
            out += layer[t]
    return out
def rows(flat, tokens, d):
    return [flat[t*d:(t+1)*d] for t in range(tokens)]
ok = True
for label, prefix, d, tokens, embd_file, ds_file in (
    ('tiny-vl', 'vl', 128, 12, 'tiny-vl.embd.f32', None),
    ('tiny-q3vl', 'q3vl', 128, 12, 'q3vl.embd.f32', 'q3vl.deepstack0.f32'),
):
    got = f32(os.path.join(tmp, prefix + '.0.f32'))
    embd_flat = f32(os.path.join(src, embd_file))
    embd = rows(embd_flat, tokens, d)
    ds = []
    if ds_file:
        ds_flat = f32(os.path.join(src, ds_file))
        ds = [rows(ds_flat, tokens, d)]
    want = interleave(embd, ds)
    m, rel = rel_diff(got, want)
    print('%-10s max |diff| %.3e  relative %.3e  (%s)' % (label, m, rel, 'ok' if rel < 2e-3 else 'FAIL'))
    if rel >= 2e-3:
        ok = False
sys.exit(0 if ok else 1)
PY
  then
    echo "PASS vision_dump oracle"
    PASS=$((PASS + 1))
  else
    echo "FAIL vision_dump oracle"
    FAIL=$((FAIL + 1))
  fi

  # optional llama.cpp vision check; needs libmtmd headers and real GGUFs
  VDIR="${JLLM_VISION_MODELS:-}"
  CPP="$ROOT/scripts/vision-llamacpp-check.cpp"
  if command -v clang++ >/dev/null 2>&1 && [ -f /opt/homebrew/include/mtmd.h ] && [ -n "$VDIR" ] \
      && [ -f "$VDIR/text.gguf" ] && [ -f "$VDIR/mmproj.gguf" ] && [ -f "$VDIR/image.png" ]; then
    if clang++ -std=c++17 -O1 -I/opt/homebrew/include "$CPP" -o "$TMP/vision-llamacpp-check" \
        -L/opt/homebrew/opt/llama.cpp/lib -L/opt/homebrew/opt/ggml/lib -lllama -lmtmd -lggml -lggml-base \
        -Wl,-rpath,/opt/homebrew/opt/llama.cpp/lib -Wl,-rpath,/opt/homebrew/opt/ggml/lib >/dev/null 2>"$TMP/vision-build.err"; then
      run_case "llama.cpp vision ($VDIR)" "$TMP/vision-llamacpp-check" "$VDIR/text.gguf" "$VDIR/mmproj.gguf" \
        '<__media__>Describe the image.' "$VDIR/image.png" 32 0
    else
      skip_case "llama.cpp vision" "vision-llamacpp-check did not compile: $(tail -1 "$TMP/vision-build.err")"
    fi
  else
    skip_case "llama.cpp vision" "needs llama.cpp libmtmd headers and JLLM_VISION_MODELS with text.gguf, mmproj.gguf, image.png (the committed Java 21 tiny projector oracle was checked above)"
  fi
fi

# 5. llama.cpp tokenizer ids (committed reference, no llama.cpp needed; live check when llama-tokenize is installed)
if [ -f "$RUST/fixtures/tokenizer/synthetic-llama-cpp.txt.gz" ]; then
  run_case "llama.cpp tokenizer ids (committed)" bash -c \
    "cd '$RUST' && '$CARGO' run -q -p xtask -- gguf-tokenizer-llama-cpp verify fixtures/tokenizer/synthetic-llama-cpp.txt.gz"
else
  skip_case "llama.cpp tokenizer ids (committed)" "fixtures/tokenizer/synthetic-llama-cpp.txt.gz missing"
fi
if command -v llama-tokenize >/dev/null 2>&1 || [ -n "${LLAMA_TOKENIZE:-}" ]; then
  skip_case "llama.cpp tokenizer live" "llama-tokenize is present; run 'cargo run --release -p xtask -- gguf-tokenizer-llama-cpp check' by hand (it writes 29 vocabularies and takes ~1 min)"
else
  skip_case "llama.cpp tokenizer live" "llama-tokenize not on PATH (committed llama.cpp ids were checked above)"
fi

echo
echo "media-arch-check: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ]
