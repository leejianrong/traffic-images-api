#!/usr/bin/env bash
# Run the API + poller and the web dev server together on free ports.
# Ctrl+C stops both quietly.
set -u
cd "$(dirname "$0")/.."

free_port() { uv run python -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'; }

api=$(free_port)
pids=()
stop() { trap - INT TERM EXIT; kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null; exit 0; }
trap stop INT TERM EXIT

(cd server && SGT_PORT=$api exec uv run sgtraffic-server >/dev/null 2>&1) &
pids+=($!)
echo "API on http://127.0.0.1:$api (the first frames take about a minute)"
(cd web && SGT_API=http://127.0.0.1:$api exec pnpm dev) &
pids+=($!)
wait
