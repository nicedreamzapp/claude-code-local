#!/bin/bash
# Brave Browser Agent — Direct MLX + Chrome DevTools Protocol (pure local)
# Double-click to launch
#
# Override the model with: MLX_MODEL=mlx-community/<model-id>

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/lib/local-common.sh"

AGENT="$HOME/.local/browser-agent/agent.py"
MODEL_NAME="${MLX_MODEL_LABEL:-Qwen4 35B-A3B}"
# Full bf16 with vision since 2026-09-16 (~62GB), so Song Forge pauses while it runs.
MLX_MODEL_DEFAULT="$GEMMA4_VL_MODEL"
export MLX_LEASE_GB="${MLX_LEASE_GB:-48}"
pause_songforge_while_running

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

exec "$MLX_PYTHON" "$AGENT"
