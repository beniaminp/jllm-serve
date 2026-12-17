#!/usr/bin/env bash
# Rust-mode converter check (no JVM): ModelConverter / QuantFile / ShardProvider against the committed Java 21
# converter hashes (`converter_java.rs`, 328 byte-identical conversions) and the no-download ConverterTest parts
# (`converter.rs`), plus the no-shard-distribution quant-cache checks (`quant_cache.rs`).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG="${JLLM_CONFIG:-/dev/null}"
nice -n 10 cargo test --manifest-path rust/Cargo.toml -q -p jllm-model \
  --test converter --test converter_java --test quant_cache
echo "rust converter check passed"
