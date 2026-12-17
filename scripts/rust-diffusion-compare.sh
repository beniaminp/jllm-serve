#!/usr/bin/env bash
# D8 media parity harness: the Rust diffusion / video / Wan examples against the committed diffusers reference
# fixtures (rust/fixtures/media/diffusion/ref/), with the same per-stage limits as the Java tests (1e-5 relative in
# f32 for Stable Diffusion / AnimateDiff, 1e-5 for Wan DIT/UMT5 and 1e-4 for the Wan VAE / pipeline).
#
# The examples replace the JVM `DiffusionCompare` / `VideoCompare` / `WanCompare` programs while the `jllm` CLI
# media subcommands (CL1) are still being wired; arguments and printed stage lines follow the Java programs.
#
# usage: scripts/rust-diffusion-compare.sh
# Environment:
#   REF_PYTHON        python3 with torch + diffusers + transformers for the live reference regeneration (default python3)
#   JLLM_DIFFUSION_MODEL  optional diffusers folder to run with a freshly generated reference instead of the committed one
#   JLLM_WAN_DIR      optional Wan 2.1 model folder with the real tokenizer for ref-wan-realtok
# Exits non-zero if an executed comparison fails; missing external tools/models are skipped with a clear message.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUST="$ROOT/rust"
FIX="$RUST/fixtures/media/diffusion"
CARGO="${CARGO:-cargo}"
export PATH="$HOME/.cargo/bin:$PATH"

PASS=0
FAIL=0
SKIP=0
run_case() { # name command...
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

echo "building the Rust media examples (release)..."
if ! (cd "$RUST" && "$CARGO" build --release -p jllm-media --examples); then
  echo "FAIL: cargo build --release -p jllm-media --examples" >&2
  exit 1
fi
EX="$RUST/target/release/examples"

DIFF_TOL="tokens=0,text=1e-5,pooled=1e-5,noise=1e-6,unet=1e-5,vae_decode=1e-5,vae_mean=1e-5,vae_std=1e-5,latents=1e-5,image=1e-5,inp_mask=1e-5,inp_masked=1e-5"
VIDEO_TOL="noise=1e-6,unet=1e-5,latents=1e-5,frames=1e-5,step 0=1e-5,step 1=1e-5,step 2=1e-5"
WAN_DIT_TOL="dit=1e-5"
WAN_VAE_TOL="vae=1e-4"
WAN_T5_TOL="umt5=1e-5"
WAN_PIPE_TOL="text prompt_embeds.f32=1e-4,text negative_embeds.f32=1e-4,latents=1e-4,video=1e-4,step 0=1e-4,step 1=1e-4,step 2=1e-4,step 3=1e-4,step 4=1e-4"

diff_case() { # label model ref
  local label="$1" model="$2" ref="$3"
  if [ ! -d "$model" ]; then
    skip_case "diffusion/$label" "model folder missing: $model"
    return
  fi
  if [ ! -f "$FIX/ref/$ref/ref.json" ]; then
    skip_case "diffusion/$label" "reference $FIX/ref/$ref missing"
    return
  fi
  JLLM_COMPARE_TOL="$DIFF_TOL" run_case "diffusion/$label" "$EX/diffusion_compare" "$model" "$FIX/ref/$ref" cpu f32
}

SD="$FIX/repo/tiny-sd"
INPAINT="$FIX/repo/tiny-inpaint"
SDXL="$FIX/repo/tiny-sdxl"
if [ ! -f "$SDXL/unet/diffusion_pytorch_model.safetensors" ] && [ -f "$ROOT/src/test/resources/diffusion/tiny-sdxl/unet/diffusion_pytorch_model.safetensors" ]; then
  # the over-1 MB tiny-sdxl/unet is not committed to fixtures; tests read it in place from the Java test resources
  SDXL="$ROOT/src/test/resources/diffusion/tiny-sdxl"
fi

diff_case "ref-txt2img-euler (tiny-sd)" "$SD" "ref-txt2img-euler"
diff_case "ref-txt2img-dpm (tiny-sdxl)" "$SDXL" "ref-txt2img-dpm"
diff_case "ref-img2img-eulera (tiny-sd)" "$SD" "ref-img2img-eulera"
diff_case "ref-inpaint-dpm (tiny-sd)" "$SD" "ref-inpaint-dpm"
diff_case "ref-inpaint9 (tiny-inpaint)" "$INPAINT" "ref-inpaint9"

# ---- video (AnimateDiff on tiny-sd)
ADAPTER="$FIX/repo/tiny-motion-adapter"
for ref in ref-video-ddim ref-video-euler ref-video-dpmpp_2m; do
  if [ ! -d "$SD/unet" ] || [ ! -d "$ADAPTER" ]; then
    skip_case "video/$ref" "tiny-sd or tiny-motion-adapter fixture missing"
    continue
  fi
  if [ ! -f "$FIX/ref/$ref/ref.json" ]; then
    skip_case "video/$ref" "reference $FIX/ref/$ref missing"
    continue
  fi
  JLLM_COMPARE_TOL="$VIDEO_TOL" run_case "video/$ref" "$EX/video_compare" "$SD" "$ADAPTER" "$FIX/ref/$ref" cpu f32
done

# ---- Wan 2.1
WAN="$FIX/repo/tiny-wan"
wan_case() { # label stage ref tol
  local label="$1" stage="$2" ref="$3" tol="$4"
  if [ ! -d "$WAN/transformer" ] || [ ! -d "$WAN/vae" ]; then
    skip_case "wan/$label" "tiny-wan fixture missing"
    return
  fi
  if [ ! -f "$FIX/ref/$ref/ref.json" ]; then
    skip_case "wan/$label" "reference $FIX/ref/$ref missing"
    return
  fi
  JLLM_COMPARE_TOL="$tol" run_case "wan/$label" "$EX/wan_compare" "$stage" "$WAN" "$FIX/ref/$ref" cpu f32
}
wan_case "ref-wan-dit" dit ref-wan-dit "$WAN_DIT_TOL"
wan_case "ref-wan-dit2" dit ref-wan-dit2 "$WAN_DIT_TOL"
wan_case "ref-wan-vae" vae ref-wan-vae "$WAN_VAE_TOL"
wan_case "ref-wan-vae2" vae ref-wan-vae2 "$WAN_VAE_TOL"
wan_case "ref-wan-t5" t5 ref-wan-t5 "$WAN_T5_TOL"
wan_case "ref-wan-pipe" pipe ref-wan-pipe "$WAN_PIPE_TOL"
wan_case "ref-wan-pipe2" pipe ref-wan-pipe2 "$WAN_PIPE_TOL"

# the real-vocabulary tokenizer ref needs the real Wan 2.1 tokenizer; not committed (256k pieces)
REAL_WAN="${JLLM_WAN_DIR:-}"
if [ -z "$REAL_WAN" ] && [ -f "$ROOT/models/Wan-AI_Wan2.1-T2V-1.3B-Diffusers/tokenizer/tokenizer.json" ]; then
  REAL_WAN="$ROOT/models/Wan-AI_Wan2.1-T2V-1.3B-Diffusers"
fi
if [ -n "$REAL_WAN" ] && [ -f "$REAL_WAN/tokenizer/tokenizer.json" ]; then
  run_case "wan/ref-wan-realtok" "$EX/wan_compare" tok "$REAL_WAN" "$FIX/ref/ref-wan-realtok" cpu f32
else
  skip_case "wan/ref-wan-realtok" "real Wan tokenizer missing (set JLLM_WAN_DIR to a Wan 2.1 Diffusers folder to run it)"
fi

# ---- optional live diffusers reference
REF_PYTHON="${REF_PYTHON:-python3}"
if "$REF_PYTHON" -I -c 'import torch, diffusers, transformers' >/dev/null 2>&1; then
  if [ -n "${JLLM_DIFFUSION_MODEL:-}" ] && [ -d "$JLLM_DIFFUSION_MODEL" ]; then
    TMP="$(mktemp -d)"
    if "$REF_PYTHON" -I "$ROOT/scripts/diffusion/reference.py" "$JLLM_DIFFUSION_MODEL" "$TMP" \
        --width 64 --height 64 --steps 3 --guidance 5 --seed 7 --scheduler euler --device cpu; then
      JLLM_COMPARE_TOL="$DIFF_TOL" run_case "diffusion/live ($JLLM_DIFFUSION_MODEL)" \
        "$EX/diffusion_compare" "$JLLM_DIFFUSION_MODEL" "$TMP" cpu f32
    else
      echo "FAIL diffusion/live: reference.py failed" >&2
      FAIL=$((FAIL + 1))
    fi
    rm -rf "$TMP"
  else
    skip_case "diffusion/live" "diffusers Python stack present, but JLLM_DIFFUSION_MODEL is not set (committed references were checked above)"
  fi
else
  skip_case "diffusion/live" "torch/diffusers/transformers not installed in $REF_PYTHON (committed diffusers references were checked above)"
fi

echo
echo "rust-diffusion-compare: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ]
