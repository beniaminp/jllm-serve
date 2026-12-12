#!/usr/bin/env bash
# Downloads the real-weight GGUF fixtures into rust/fixtures/cache/models/ (git-ignored).
# Resumable (curl -C -), skips files that already have the expected size.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${JLLM_MODELS_DIR:-$here/../../fixtures/cache/models}"
mkdir -p "$dest"
# name|repo|expected size in bytes
files=(
  "Qwen3-0.6B-Q8_0.gguf|Qwen/Qwen3-0.6B-GGUF|639446688"
  "Qwen3-0.6B-Q4_0.gguf|unsloth/Qwen3-0.6B-GGUF|382156480"
  "Qwen3-0.6B-Q4_K_M.gguf|unsloth/Qwen3-0.6B-GGUF|396705472"
  "Qwen3-0.6B-Q6_K.gguf|unsloth/Qwen3-0.6B-GGUF|495107776"
)
for e in "${files[@]}"; do
  IFS='|' read -r name repo size <<<"$e"
  f="$dest/$name"
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then echo "ok   $name"; continue; fi
  echo "get  $name ($repo)"
  curl -fL --silent --show-error --retry 5 -C - -o "$f" "https://huggingface.co/$repo/resolve/main/$name"
  [ "$(stat -c %s "$f")" = "$size" ] || { echo "size mismatch for $name (want $size)" >&2; exit 1; }
done
