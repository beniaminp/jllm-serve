#!/usr/bin/env bash
# Gemma 4 12B Q4_K_M on the CPU NEON backend. Uses JLLM_GEMMA4_GGUF or the main checkout's downloaded model;
# skips clearly when the 7.1 GB checkpoint is absent. The tokenizer fallback uses tokenizer.json next to a local
# model directory (model.dir/tokenizers/google_gemma-4-12b-it) or downloads it from google/gemma-4-12b-it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG=/dev/null
MODEL="${JLLM_GEMMA4_GGUF:-/Users/beniaminp/IdeaProjects/jllm-serve/models/unsloth_gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_M.gguf}"
if [ ! -f "$MODEL" ]; then
  echo "SKIPPED: Gemma 4 12B GGUF not present at $MODEL (set JLLM_GEMMA4_GGUF)"
  exit 0
fi
export JLLM_GEMMA4_GGUF="$MODEL"
(cd "$ROOT/rust" && cargo test -p jllm-engine --test gemma4_real -- --nocapture)
