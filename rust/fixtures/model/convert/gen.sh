#!/bin/sh
# Regenerates the tiny checkpoints the converter tests convert (docs/13-converter.md §13.8).
#   usage: fixtures/model/convert/gen.sh [out-dir]      default: rust/fixtures/cache/tiny-hf  (git-ignored)
# Needs python3 (+ numpy for the FP8 / MLX ones). Deterministic: the same seed gives the same bytes.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
out=${1:-$root/rust/fixtures/cache/tiny-hf}
mk="$root/scripts/make-tiny-model.py"
mkdir -p "$out"
for fam in llama mistral qwen2 llama3rope glm glmedge glm4 phi3 phi3short phi3mha phi3nowin gemma2 gemma3 gemma4 \
           mamba mamba3 qwen3moe qwen3moeall deepseek_v2 deepseek_v2q deepseek_v3 qwen3next qwen3next2 \
           gptoss gptoss_mxfp4 llama4 llama4mix granite nemotronh jamba; do
  python3 "$mk" "$out/$fam" "$fam" > /dev/null
done
python3 "$mk" "$out/gemma3mm" gemma3mm > /dev/null
python3 "$mk" "$out/llama-bias" llama --attention-bias > /dev/null
python3 "$mk" "$out/llama-gqa-hd64" llama --head-dim 64 --seed 7 > /dev/null
python3 "$here/gen_quantized.py" "$out"
echo "tiny checkpoints in $out"
