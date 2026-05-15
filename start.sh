#!/usr/bin/env bash
#
# One-shot launcher for the local teleprompter.
#
# Boots four processes:
#   1. livekit-server         (--dev mode, ws://localhost:7880, devkey/secret)
#   2. Nemotron STT server    (stt-server/, port 8000)
#   3. LiveKit agent          (agent/)
#   4. Next.js frontend       (frontend/, port 3000)
#
# On first run, installs everything. Re-runs skip setup if the relevant
# venvs / node_modules already exist.
#
# Press Ctrl-C to stop everything.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

LIVEKIT_DIR="$ROOT/livekit-server"
STT_DIR="$ROOT/stt-server"
AGENT_DIR="$ROOT/agent"
FRONTEND_DIR="$ROOT/frontend"

# Local-dev LiveKit defaults. Match what `livekit-server --dev` prints
# ("no keys provided, using placeholder keys").
LK_URL="ws://localhost:7880"
LK_KEY="devkey"
LK_SECRET="secret"
AGENT_NAME_VAL="local-teleprompter"

color() { printf "\033[1;%sm[%s]\033[0m %s\n" "$1" "$2" "$3"; }
log() { color "36" "start" "$*"; }
warn() { color "33" "start" "$*" >&2; }
err() { color "31" "start" "$*" >&2; }

# ---------------------------------------------------------------------------
# Prereq checks
# ---------------------------------------------------------------------------

need() {
  command -v "$1" >/dev/null 2>&1 || {
    err "Missing prerequisite: $1"
    err "$2"
    exit 1
  }
}

need python3 "Install Python 3.10+ (e.g. 'brew install python@3.13')."
need uv      "Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
need pnpm    "Install with: npm install -g pnpm  (or 'brew install pnpm')."
need curl    "Install curl."
need lsof    "Install lsof (preinstalled on macOS)."

# ---------------------------------------------------------------------------
# Port pre-flight. We use fixed ports for everything; if any are taken we
# bail out instead of letting Next.js silently fall back to 3001 (which
# leaves the browser pointing at a stale dev server with stale env, which
# is exactly the failure mode that produces "Agent joined the room but did
# not complete initializing" errors that look like agent bugs).
# ---------------------------------------------------------------------------

ports_in_use=()
for p in 3000 7880 8000; do
  pids=$(lsof -iTCP:"$p" -sTCP:LISTEN -t 2>/dev/null || true)
  if [ -n "$pids" ]; then
    ports_in_use+=("$p:$pids")
  fi
done

if [ "${#ports_in_use[@]}" -gt 0 ]; then
  err "Port conflict — these are already in use:"
  for entry in "${ports_in_use[@]}"; do
    port="${entry%%:*}"; pids="${entry#*:}"
    err "  port $port held by pid(s) $pids — $(ps -p ${pids%% *} -o command= 2>/dev/null | head -c 80)"
  done
  err
  err "Likely a previous ./start.sh, pnpm dev, or livekit-server is still running."
  err "Kill them and re-run. Quick option:"
  err "  for p in 3000 7880 8000; do pids=\$(lsof -iTCP:\$p -sTCP:LISTEN -t 2>/dev/null); [ -n \"\$pids\" ] && kill \$pids; done"
  exit 1
fi

# ---------------------------------------------------------------------------
# Locate or install livekit-server (the installer enforces a min version, so
# we run it every time — it's a no-op when everything's already current).
# ---------------------------------------------------------------------------

( cd "$LIVEKIT_DIR" && bash install.sh )

if [ -x "$LIVEKIT_DIR/bin/livekit-server" ]; then
  LK_BIN="$LIVEKIT_DIR/bin/livekit-server"
elif command -v livekit-server >/dev/null 2>&1; then
  LK_BIN="$(command -v livekit-server)"
else
  err "livekit-server is not available after install. Aborting."
  exit 1
fi
log "Using livekit-server: $LK_BIN ($("$LK_BIN" --version 2>/dev/null | head -n1))"

# ---------------------------------------------------------------------------
# One-time setup for STT, agent, frontend
# ---------------------------------------------------------------------------

if [ ! -d "$STT_DIR/.venv" ]; then
  log "First-time setup: installing the Nemotron STT server."
  log "This pulls torch + nemo-toolkit (multi-GB) and may take 10+ minutes."
  ( cd "$STT_DIR" && bash install.sh )
fi

if [ ! -d "$AGENT_DIR/.venv" ]; then
  log "Installing agent dependencies (uv sync)."
  ( cd "$AGENT_DIR" && uv sync )
fi

if [ ! -d "$FRONTEND_DIR/node_modules" ]; then
  log "Installing frontend dependencies (pnpm install)."
  ( cd "$FRONTEND_DIR" && pnpm install )
fi

# ---------------------------------------------------------------------------
# Make sure each subprocess sees the local LiveKit creds, regardless of
# whatever happens to be in {agent,frontend}/.env.local.
# Both projects load .env.local via dotenv and Next.js, which give precedence
# to existing process env in dev. Setting them here wins.
# ---------------------------------------------------------------------------

export LIVEKIT_URL="$LK_URL"
export LIVEKIT_API_KEY="$LK_KEY"
export LIVEKIT_API_SECRET="$LK_SECRET"
export AGENT_NAME="$AGENT_NAME_VAL"

# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------

PIDS=()
SHUTTING_DOWN=0

# Walk the full process tree rooted at `pid` (BFS) and return every PID.
# We need this because `livekit-agents dev` and `next dev --turbopack` both
# fork worker subprocesses that don't always honour a SIGTERM sent only to
# the immediate child — and process-group tricks aren't reliable across the
# zoo of node/python wrappers we're launching (uv → python → node-gyp →
# next, etc).
collect_tree() {
  local root="$1"
  local result="$root"
  local queue="$root"
  while [ -n "$queue" ]; do
    local next=""
    for p in $queue; do
      local kids
      kids=$(pgrep -P "$p" 2>/dev/null || true)
      if [ -n "$kids" ]; then
        result="$result $kids"
        next="$next $kids"
      fi
    done
    queue="$next"
  done
  echo "$result"
}

kill_tree() {
  local sig="$1" pid="$2"
  local tree
  tree=$(collect_tree "$pid")
  for p in $tree; do
    kill "-$sig" "$p" 2>/dev/null || true
  done
}

cleanup() {
  if [ "$SHUTTING_DOWN" -eq 1 ]; then return; fi
  SHUTTING_DOWN=1
  echo
  log "Shutting down..."

  # First pass: SIGTERM each process tree we launched.
  for pid in "${PIDS[@]}"; do
    kill_tree TERM "$pid"
  done

  # Pattern-based pass: anything whose command line still references our
  # project root — catches re-parented forks (livekit-agents dev mode and
  # next dev --turbopack both fork worker processes that don't always
  # honor SIGTERM through the parent). Scoped to "$ROOT" so it can't
  # accidentally clobber unrelated processes on the box.
  pkill -TERM -f "$ROOT/" 2>/dev/null || true

  sleep 2

  # SIGKILL stragglers — both trees and pattern-matched.
  for pid in "${PIDS[@]}"; do
    kill_tree KILL "$pid"
  done
  pkill -KILL -f "$ROOT/" 2>/dev/null || true

  # Final port-level safety net.
  for p in 3000 7880 8000; do
    local pids
    pids=$(lsof -iTCP:"$p" -sTCP:LISTEN -t 2>/dev/null || true)
    [ -n "$pids" ] && kill -KILL $pids 2>/dev/null || true
  done

  wait 2>/dev/null || true
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup' EXIT

# ---------------------------------------------------------------------------
# 1. livekit-server  (start first, fastest to come up)
# ---------------------------------------------------------------------------

log "Starting livekit-server --dev on $LK_URL ..."
(
  exec "$LK_BIN" --dev --bind 127.0.0.1 \
    > "$ROOT/.livekit-server.log" 2>&1
) &
LK_PID=$!
PIDS+=($LK_PID)

# Wait for the HTTP signaling server to be up.
log "Waiting for livekit-server..."
LK_OK=0
for i in $(seq 1 30); do
  if curl -sf -o /dev/null http://localhost:7880 2>/dev/null; then
    LK_OK=1
    break
  fi
  if ! kill -0 "$LK_PID" 2>/dev/null; then
    err "livekit-server exited before becoming ready. See .livekit-server.log"
    exit 1
  fi
  sleep 1
done
if [ "$LK_OK" -ne 1 ]; then
  err "livekit-server did not become ready within 30s. See .livekit-server.log"
  exit 1
fi
log "livekit-server ready."

# ---------------------------------------------------------------------------
# 2. STT server
# ---------------------------------------------------------------------------

log "Starting Nemotron STT server on http://localhost:8000 ..."
(
  cd "$STT_DIR"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  exec python server.py
) &
PIDS+=($!)

log "Waiting for STT server to load the model..."
STT_OK=0
for i in $(seq 1 240); do
  if curl -sf http://localhost:8000/health 2>/dev/null | grep -q '"model_loaded": *true'; then
    STT_OK=1
    break
  fi
  if ! kill -0 "${PIDS[1]}" 2>/dev/null; then
    err "STT server exited before becoming ready."
    exit 1
  fi
  sleep 1
done
if [ "$STT_OK" -ne 1 ]; then
  err "STT server did not become ready within 4 minutes."
  exit 1
fi
log "STT server ready."

# ---------------------------------------------------------------------------
# 3. LiveKit agent
# ---------------------------------------------------------------------------

log "Starting LiveKit teleprompter agent..."
(
  cd "$AGENT_DIR"
  exec uv run python src/agent.py dev
) &
PIDS+=($!)

# ---------------------------------------------------------------------------
# 4. Frontend
# ---------------------------------------------------------------------------

log "Starting frontend on http://localhost:3000 ..."
(
  cd "$FRONTEND_DIR"
  exec pnpm dev
) &
PIDS+=($!)

log "All four processes are running."
log "Open http://localhost:3000 in your browser."
log "Press Ctrl-C to stop everything."

# ---------------------------------------------------------------------------
# Babysit: if any child dies, take everything down.
# ---------------------------------------------------------------------------

while true; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      err "Process $pid exited unexpectedly — shutting down the rest."
      exit 1
    fi
  done
  sleep 2
done
