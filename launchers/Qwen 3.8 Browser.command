#!/bin/bash
# Qwen 3.8 Browser — the Brave Browser Agent, driven by Qwen3.8-27B Heretic (full bf16).
# Double-click to launch. Same agent and Brave DevTools setup as "Browser Agent.command";
# only the model differs. The model is ~50 GB, so like "Qwen 3.8 Heretic.command" this
# pauses Song Forge on start and puts it back when you quit (or close the window).

# Weights are ~50 GB; forge_guard caps non-forge seats near 50, so ask for 48
# (same reasoning as the Qwen 3.8 Heretic launcher). Must be set before sourcing
# local-common.sh, which defaults it to 28.
export MLX_LEASE_GB="${MLX_LEASE_GB:-48}"
export HF_HUB_OFFLINE=1   # already cached — never start a surprise download

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/lib/local-common.sh"

PLIST="$HOME/Library/LaunchAgents/com.nicedreamz.songforge-m5-stack.plist"
FORGE_STOPPED=0

restore_forge() {
  # The model lives in a separate server on :4000 — unload it so Song Forge gets its memory back.
  _stop_mlx_server >/dev/null 2>&1
  [ "$FORGE_STOPPED" = "1" ] || return 0
  echo ""
  echo "  putting Song Forge back..."
  launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null || launchctl load "$PLIST" 2>/dev/null
  launchctl start com.nicedreamz.songforge-m5-stack 2>/dev/null
  for _ in $(seq 1 30); do
    if curl -s -m 3 http://127.0.0.1:8767/api/status 2>/dev/null | grep -q '"ace_up": *true'; then
      echo "  Song Forge is back up."
      return 0
    fi
    sleep 2
  done
  echo "  (Song Forge is restarting in the background.)"
}
trap restore_forge EXIT INT TERM

if curl -s -m 3 http://127.0.0.1:8767/api/status 2>/dev/null | grep -q '"ace_up"'; then
  clear
  echo ""
  echo "  ■ Song Forge stopped — to resume Song Forge, just close this terminal."
  echo ""
  # Never cut off a paying customer's song: wait for running jobs to finish.
  while curl -s -m 3 http://127.0.0.1:8767/api/status 2>/dev/null \
        | grep -Eq '"(jobs_running|queue_depth)": *[1-9]'; do
    echo "  a customer song is rendering, waiting for it to finish..."
    sleep 10
  done
  launchctl bootout "gui/$(id -u)/com.nicedreamz.songforge-m5-stack" 2>/dev/null
  for port in 8001 8767 9420; do
    p=$(lsof -nP -iTCP:$port -sTCP:LISTEN -t 2>/dev/null | head -1)
    [ -n "$p" ] && kill "$p" 2>/dev/null
  done
  FORGE_STOPPED=1
  sleep 3

  # Backstop for closing the WINDOW (which skips the trap above). This guardian
  # is nohup'd so the window-close SIGHUP can't kill it; it watches THIS
  # launcher's pid and, the moment the launcher dies by any means, brings Song
  # Forge back — but only if it's actually down, so it won't double-start when
  # the clean-exit trap already handled it.
  LAUNCHER_PID=$$
  UID_NUM=$(id -u)
  # setsid: own process group so closing the model can't kill this watcher (2026-10-16)
  nohup /usr/bin/perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash -c '
    while kill -0 '"$LAUNCHER_PID"' 2>/dev/null; do sleep 2; done
    sleep 2
    pkill -f "mlx-native-server/server.py" 2>/dev/null; sleep 3
    if ! curl -s -m 3 http://127.0.0.1:8767/api/status >/dev/null 2>&1; then
      launchctl bootstrap "gui/'"$UID_NUM"'" "'"$PLIST"'" 2>/dev/null \
        || launchctl load "'"$PLIST"'" 2>/dev/null
      launchctl start com.nicedreamz.songforge-m5-stack 2>/dev/null
    fi
  ' >/dev/null 2>&1 &
  disown
fi

AGENT="$HOME/.local/browser-agent/agent.py"
MODEL_NAME="${MLX_MODEL_LABEL:-Qwen4 35B-A3B}"
MLX_MODEL_DEFAULT="/Users/dtribe/.cache/huggingface/hub/Qwen4-35B-A3B-FP8-MLX-mxfp8"   # 12/09: Qwen4

# Browser mode: force-restart so MLX_BROWSER_MODE=1 is picked up even if a
# non-browser-mode server is already running.
export MLX_BROWSER_MODE=1
force_restart_mlx_server "${MLX_MODEL:-$MLX_MODEL_DEFAULT}" \
  "  Loading $MODEL_NAME in browser mode..."

# Brave + browser-broker (2026-09-16). Since 2026-09-05 the real Brave listens on 9229 and the
# broker's proxy owns 9222. The old block here quit Brave and relaunched it ON 9222 whenever 9222
# was quiet — which steals the proxy's port and knocks every other agent off. Now: bring Brave up
# on 9229 via the broker's own launcher (no-op if it is already there), then make sure the proxy
# is serving 9222.
BROKER="$HOME/Scripts/browser-broker"
if ! lsof -nP -iTCP:9222 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "  Starting Brave for the browser agent..."
  bash "$BROKER/launch-browser.sh" >/dev/null 2>&1
  launchctl kickstart "gui/$(id -u)/com.browser-broker" >/dev/null 2>&1 &
  echo -n "  Waiting for the browser port"
  for i in $(seq 1 45); do
    if curl -s -m 2 http://127.0.0.1:9222/json/version >/dev/null 2>&1; then echo " ready!"; break; fi
    echo -n "."
    sleep 1
  done
  if ! curl -s -m 2 http://127.0.0.1:9222/json/version >/dev/null 2>&1; then
    echo ""
    echo "  ERROR: the browser port (9222) didn't open. See $BROKER/broker.log"
    exit 1
  fi
fi

# Always ensure at least one page-type tab is registered with CDP, regardless
# of whether Brave was already running. On macOS, Brave can keep the debug
# port open even when every window is closed — lsof sees the port, but /json
# returns zero page targets, and the agent bails with "No browser pages".
echo -n "  Checking for Brave page tab"
for i in $(seq 1 10); do
  if curl -s http://127.0.0.1:9222/json 2>/dev/null | grep -q '"type": "page"'; then
    echo " ready!"
    break
  fi
  echo -n "."
  sleep 1
done
if ! curl -s http://127.0.0.1:9222/json 2>/dev/null | grep -q '"type": "page"'; then
  echo "  No page tab found — creating new tab..."
  curl -s -X PUT 'http://127.0.0.1:9222/json/new' >/dev/null 2>&1
  sleep 1
fi

clear
echo ""
echo "  ╔═══════════════════════════════════════════════╗"
echo "  ║  Brave Browser Agent                          ║"
echo "  ║  $MODEL_NAME · MLX · Brave DevTools           ║"
echo "  ║  iframes + Shadow DOM · 100% local            ║"
echo "  ╚═══════════════════════════════════════════════╝"
echo ""

"$MLX_PYTHON" "$AGENT"
# (no exec — so the trap runs and Song Forge comes back when you quit)
