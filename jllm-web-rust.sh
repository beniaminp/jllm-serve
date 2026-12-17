#!/bin/sh
# Launcher for the Rust web console (work package W1-W7 / R2), the native equivalent of jllm-web/run.sh:
#   ./jllm-web-rust.sh [Spring Boot options, e.g. --server.port=9000 --jllm.web.api-key=secret]
#
# Starts the console at http://127.0.0.1:8090/ (it reads application.properties, JLLM_WEB_* environment variables
# and --jllm.web.* options like the Java console; engine settings still come from jllm.properties,
# $JLLM_CONFIG and jllm.web.settings-file). Environment:
#   JLLM_CONSOLE_BIN  binary to run (default: <repo>/rust/target/release/jllm-console)
#   JLLM_NO_BUILD     set to skip the cargo build when the binary is missing
#   CARGO             cargo used for the optional build (default: cargo)
#   JLLM_API_KEY      falls back to the console API key when JLLM_WEB_APIKEY is unset ("none" disables)
#   JLLM_AUTOLOAD     falls back to jllm.web.autoload when JLLM_WEB_AUTOLOAD is unset
#   JLLM_CONFIG       external engine settings file (as with ./jllm-rust and Java ./jllm)
#   SSL_CERT_FILE     CA bundle trusted by Hub/image downloads (JLLM_EXTRA_CA_CERT is the Docker entrypoint's feature)
# There is no JVM: JAVA_OPTS, JLLM_XMX heap boxes and JLLM_HEAP_PERCENT do not apply; JLLM_XMX / JLLM_DIRECT_MEMORY
# still feed the context planner as in jllm-rust (rust/docs/38-release.md).
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${JLLM_CONSOLE_BIN:-$DIR/rust/target/release/jllm-console}"
if [ ! -x "$BIN" ]; then
  if [ -n "${JLLM_NO_BUILD:-}" ]; then
    echo "jllm-web-rust: $BIN is not built and JLLM_NO_BUILD is set; run: (cd $DIR/rust && cargo build --release --locked -p jllm-cli --bin jllm-console)" >&2
    exit 1
  fi
  echo "jllm-web-rust: $BIN is missing; building it (cargo build --release --locked -p jllm-cli --bin jllm-console)..." >&2
  (cd "$DIR/rust" && "${CARGO:-cargo}" build --release --locked -p jllm-cli --bin jllm-console) >&2
fi
exec "$BIN" "$@"
