#!/usr/bin/env bash
# W7: the console front end is unchanged and served by the Rust console; node JS tests pass.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
node "$ROOT/jllm-web/src/test/js/audio-edit-test.js"
node "$ROOT/jllm-web/src/test/js/markdown-stream-test.js"
diff -rq "$ROOT/jllm-web/src/main/resources/static" "$ROOT/rust/crates/jllm-server/static"
(cd "$ROOT/rust" && cargo test -p jllm-server --test console_w7)
