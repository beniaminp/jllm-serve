#!/bin/sh
# Starts the Rust jllm server in the container (Dockerfile.rust). Environment:
#   JLLM_HOST          bind address when serve is started (default 0.0.0.0, so the published port is reachable)
#   JLLM_PORT          bind port when serve is started (default 8090; the image exposes it and checks /health on it)
#   JLLM_CONFIG        properties file for the layered settings (--config <file> wins; unset: ./jllm.properties in
#                      /data when it exists, on top of the bundled defaults)
#   JLLM_XMX           flat-cache budget for backend.ctx=auto, read by the Rust context planner (no JVM heap exists;
#                      the container's memory limit is the real limit)
#   JLLM_DIRECT_MEMORY paged-cache budget for backend.ctx=auto (a size such as 16g, or "default"; again no JVM option)
#   HF_TOKEN           Hugging Face token for gated or private models (HUGGING_FACE_HUB_TOKEN also works)
#   JLLM_API_KEY       not supported by Rust `serve` yet: warned about and ignored (the server has no key filter)
#   JLLM_AUTOLOAD      not supported by Rust `serve` yet: warned about and ignored (set model.repo / pass --model)
#
# Arguments after the image name:
#   no arguments       start `serve` on JLLM_HOST:JLLM_PORT
#   --help / -h        passed to the binary unchanged (usage on stderr, exit 0)
#   <command> [...]    a jllm command (chat, run, serve, config, download, transcribe, speak, bench, ...); `serve` gets
#                      the container host/port defaults in front, later flags override them
#   --key value ...    Java-image style flags without a command are passed to `serve` (e.g. --server.port=9000)
set -eu
DATA_DIR="${JLLM_DATA_DIR:-/data}"
BIN="${JLLM_BIN:-/opt/jllm/jllm}"
HOST="${JLLM_HOST:-0.0.0.0}"
PORT="${JLLM_PORT:-8090}"
cd "$DATA_DIR"

run_serve() {
  if [ -n "${JLLM_API_KEY:-}" ]; then
    echo "jllm: warning: JLLM_API_KEY is ignored by the Rust server (no key authentication yet); use JLLM_HOST=127.0.0.1 or put an authenticating proxy in front" >&2
  fi
  if [ -n "${JLLM_AUTOLOAD:-}" ]; then
    echo "jllm: warning: JLLM_AUTOLOAD is not supported by the Rust server; pass --model <repo> or set model.repo in JLLM_CONFIG" >&2
  fi
  exec "$BIN" serve --host "$HOST" --port "$PORT" "$@"
}

if [ "$#" -eq 0 ]; then
  run_serve
fi
case "$1" in
  -h|--help)
    exec "$BIN" "$@"
    ;;
  serve)
    shift
    run_serve "$@"
    ;;
  download|chat|run|image|video|transcribe|speak|bench|config)
    exec "$BIN" "$@"
    ;;
  -*)
    # Java image style: flags after the image name are options of the server, not a command word.
    run_serve "$@"
    ;;
  *)
    # Not a command we inject for: let the binary print its own unknown-command error and exit 2.
    exec "$BIN" "$@"
    ;;
esac
