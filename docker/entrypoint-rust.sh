#!/bin/sh
# Starts the Rust web console in the container (Dockerfile.rust): the native equivalent of docker/entrypoint.sh.
# Environment:
#   JLLM_API_KEY        the key the console and the /v1 API require (Authorization: Bearer <key>). Unset: a random key
#                       is generated on first start, kept in /data/.jllm-api-key and printed to the log. "none": no key
#                       (only when something in front of the container does authentication).
#   JLLM_AUTOLOAD       models to load at start, comma separated (exported as JLLM_WEB_AUTOLOAD)
#   JLLM_EXTRA_CA_CERT  a PEM file (mounted into the container) with the CA of a TLS-intercepting proxy; added to the
#                       system CA bundle in a private copy and exported as SSL_CERT_FILE for ureq/rustls downloads
#   HF_TOKEN            Hugging Face token for gated or private models
#   JLLM_HOST           bind address passed as --server.address (default 0.0.0.0, so the published port is reachable)
#   JLLM_PORT           bind port passed as --server.port (default 8090; the image exposes it and checks / on it)
#   JLLM_CONFIG         properties file for engine settings (--config/./jllm.properties as in Java)
#   JLLM_XMX / JLLM_DIRECT_MEMORY   context-planner budgets for backend.ctx=auto (no JVM heap exists)
#   JLLM_CONSOLE_BIN    console binary path override (default /opt/jllm/jllm-console)
#   JLLM_BIN            jllm CLI binary path override (default /opt/jllm/jllm)
#
# Arguments after the image name:
#   no arguments        start the console with --server.address=$JLLM_HOST --server.port=$JLLM_PORT
#   --help / -h         console usage on stderr, exit 0
#   console [opts...]   explicitly start the console; options are passed after the defaults
#   --key value ...     Java-image style options go to the console (e.g. --server.port=9000)
#   jllm [args...]      run the jllm CLI (ten subcommands, e.g. `jllm config` or `jllm --help`)
#   serve|run|config|...  a jllm subcommand runs the CLI directly (jllm serve, config, download, chat, image, ...)
#   anything else       passed to the jllm CLI, which prints its unknown-command message and exits 2
set -eu
DATA_DIR="${JLLM_DATA_DIR:-/data}"
CONSOLE_BIN="${JLLM_CONSOLE_BIN:-/opt/jllm/jllm-console}"
CLI_BIN="${JLLM_BIN:-/opt/jllm/jllm}"
HOST="${JLLM_HOST:-0.0.0.0}"
PORT="${JLLM_PORT:-8090}"
cd "$DATA_DIR"

run_console() {
  key="${JLLM_API_KEY:-}"
  if [ -z "$key" ]; then
    if [ ! -s .jllm-api-key ]; then
      (umask 077 && head -c 24 /dev/urandom | base64 | tr -d '/+=\n' > .jllm-api-key)
    fi
    key="$(cat .jllm-api-key)"
    echo "jllm: the console and the API require this key (kept in $DATA_DIR/.jllm-api-key):"
    echo "jllm:   $key"
  elif [ "$key" = "none" ]; then
    key=""
    echo "jllm: warning: no API key (JLLM_API_KEY=none): anyone who reaches the port can download models and delete files"
  fi
  # Passed through the environment (Spring relaxed binding), so the key does not appear in the process list.
  export JLLM_WEB_APIKEY="$key"
  [ -n "${JLLM_AUTOLOAD:-}" ] && export JLLM_WEB_AUTOLOAD="$JLLM_AUTOLOAD"

  if [ -n "${JLLM_EXTRA_CA_CERT:-}" ]; then
    if [ ! -f "$JLLM_EXTRA_CA_CERT" ] || ! grep -q -e '-----BEGIN CERTIFICATE-----' "$JLLM_EXTRA_CA_CERT" 2>/dev/null; then
      echo "jllm: no certificate in $JLLM_EXTRA_CA_CERT" >&2
      exit 1
    fi
    bundle="${TMPDIR:-/tmp}/jllm-ca-bundle.crt"
    sys=""
    for f in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem /etc/ssl/ca-bundle.pem; do
      if [ -f "$f" ]; then
        sys="$f"
        break
      fi
    done
    if [ -n "$sys" ]; then
      cat "$sys" "$JLLM_EXTRA_CA_CERT" > "$bundle"
    else
      cp "$JLLM_EXTRA_CA_CERT" "$bundle"
    fi
    chmod 600 "$bundle"
    export SSL_CERT_FILE="$bundle"
    export CURL_CA_BUNDLE="$bundle"
  fi

  exec "$CONSOLE_BIN" --server.address="$HOST" --server.port="$PORT" "$@"
}

if [ "$#" -eq 0 ]; then
  run_console
fi
case "$1" in
  -h|--help)
    exec "$CONSOLE_BIN" "$@"
    ;;
  console)
    shift
    if [ "$#" -gt 0 ] && { [ "$1" = "-h" ] || [ "$1" = "--help" ]; }; then
      exec "$CONSOLE_BIN" "$@"
    fi
    run_console "$@"
    ;;
  jllm)
    shift
    exec "$CLI_BIN" "$@"
    ;;
  serve|download|chat|run|image|video|transcribe|speak|bench|config)
    exec "$CLI_BIN" "$@"
    ;;
  -*)
    run_console "$@"
    ;;
  *)
    exec "$CLI_BIN" "$@"
    ;;
esac
