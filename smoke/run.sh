#!/bin/sh
# Browser-level smoke test (see smoke/frontend.smoke.js):
#   1. builds a debug binary,
#   2. starts it on a local port with a dead backend (the binary binds
#      immediately regardless of the backend; provider initialization
#      runs in the background),
#   3. waits for /health,
#   4. runs the jsdom click-through against it,
#   5. kills the server and propagates the smoke exit code.
#
# Usage: smoke/run.sh [PORT]        (default port: 5052)
# Requires: Node.js >= 18 and `npm install` inside smoke/ (fetches jsdom).
set -u

PORT="${1:-${SMOKE_PORT:-5052}}"
BASE="http://127.0.0.1:${PORT}"

cd "$(dirname "$0")/.." || exit 1

# 1. Build (debug is fine — the smoke exercises HTTP behavior, not speed).
cargo build --quiet || exit 1

# 2. Start the server with a dead backend host (immediate connection
#    refused). The HTTP server binds immediately — provider
#    initialization runs in the background, so a dead backend no longer
#    delays the bind at all.
#    --retry-attempts 1: the smoke never succeeds against the dead
#    backend, so the background initialization only ever fails; one
#    attempt keeps it from burning through the default 5-attempt
#    exponential-backoff probe chain for no reason (it no longer delays
#    the bind itself).
#    --host 127.0.0.1: the smoke server is loopback-only (no API key is
#    configured, so it must not be reachable from other hosts on a shared
#    dev machine / CI runner while the smoke runs).
./target/debug/ltengine --host 127.0.0.1 --port "$PORT" --backend-host 127.0.0.1:1 --retry-attempts 1 >/dev/null 2>&1 &
SERVER_PID=$!

cleanup() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 3. Wait for /health (up to 60 s).
i=0
until [ "$i" -ge 60 ]; do
    if curl -sf "$BASE/health" >/dev/null 2>&1; then
        break
    fi
    i=$((i + 1))
    sleep 1
done
if ! curl -sf "$BASE/health" >/dev/null 2>&1; then
    echo "FAIL: server never became healthy on $BASE" >&2
    exit 1
fi

# 4. Run the jsdom click-through.
SMOKE_BASE_URL="$BASE" node smoke/frontend.smoke.js
STATUS=$?

exit $STATUS
