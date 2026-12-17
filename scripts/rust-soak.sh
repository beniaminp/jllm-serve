#!/usr/bin/env bash
# Bounded integration soak for the Rust engine and HTTP server (work package E9, rust/docs/37-integration-and-soak.md).
#
#   scripts/rust-soak.sh [seconds]
#
# Runs the ignored long soak tests of jllm-engine and jllm-server for the given duration (default 30 seconds, or
# JLLM_SOAK_SECONDS when no argument is given). The normal `cargo test -p ...` runs the same workloads for 2 seconds
# (CI-safe), while the ignored tests default to 24 hours when JLLM_SOAK_SECONDS is not set.
set -euo pipefail
cd "$(dirname "$0")/../rust"
export PATH="$HOME/.cargo/bin:$PATH"
DURATION="${1:-${JLLM_SOAK_SECONDS:-30}}"
export JLLM_SOAK_SECONDS="$DURATION"
echo "rust soak: engine and HTTP server for ${DURATION}s"
cargo test -p jllm-engine --test soak -- --ignored --nocapture
cargo test -p jllm-server --test soak -- --ignored --nocapture
