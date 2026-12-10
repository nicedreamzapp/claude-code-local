#!/bin/bash
# Qwen4 35B-A3B — YOUR terminal, running Matt's everyday local model (Qwen4 35B-A3B, MLX mxfp8, via localone; DaisyRose until 12/09).
# Double-click to launch.
#
# Your own agent engine (../agent/agent.py): framed input box, live context %%,
# your typed text in soft blue, /resume, slash commands. No cloud, no billing.
#
# THE MAX-PRECISION ONE: full bfloat16 (~50 GB), refusals removed, Qwen's
# newest 27B. It is big enough that it needs Song Forge stopped while it runs,
# so this launcher pauses Song Forge on start and puts it back when you quit.

set -u
PLIST="$HOME/Library/LaunchAgents/com.nicedreamz.songforge-m5-stack.plist"
FORGE_STOPPED=0

restore_forge() {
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

# If Song Forge is up, it holds the memory this 50 GB model needs.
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
  # setsid: its own process group, so Moonstone closing the model (which stops the whole
  # group) can't take this watcher down with it and leave Song Forge off (2026-10-16)
  nohup /usr/bin/perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash -c '
    while kill -0 '"$LAUNCHER_PID"' 2>/dev/null; do sleep 2; done
    sleep 2
    if ! curl -s -m 3 http://127.0.0.1:8767/api/status >/dev/null 2>&1; then
      launchctl bootstrap "gui/'"$UID_NUM"'" "'"$PLIST"'" 2>/dev/null \
        || launchctl load "'"$PLIST"'" 2>/dev/null
      launchctl start com.nicedreamz.songforge-m5-stack 2>/dev/null
    fi
  ' >/dev/null 2>&1 &
  disown
fi

cd "$HOME/Desktop/PROJECTS/ineedhemp website" 2>/dev/null || cd "$HOME"

export AGENT_TITLE="Qwen4 35B-A3B"
export AGENT_MODEL="/Users/dtribe/.cache/huggingface/hub/Qwen4-35B-A3B-FP8-MLX-mxfp8"   # 12/09: Qwen4 via localone (agent.py routes it)
export AGENT_BACKEND="mlx"
export AGENT_DIALECT="native"
# forge_guard caps any non-Song-Forge reservation at ~50GB, so ask for 48 —
# 56 could NEVER be granted and the launcher hung waiting for it. The model's
# real ~50GB use slightly overruns 48, which forge_guard charges but never
# kills; with Song Forge stopped the box has ~100GB free, so no swap.
export AGENT_LEASE_NAME="agent-qwen38"
export AGENT_LEASE_GB="48"

# Firm knowledge (store / invoice / email / shipping), refreshed each launch.
# 11/15 speed: no full CLAUDE.md copy (its hard rules and rules-file table are already in the
# map) and the short map. Start-up read went from ~21.6k to ~10.7k tokens.
export AGENT_MAP="short"
export AGENT_TEMP="0"

"${AGENT_PYTHON:-$HOME/.local/mlx-server/bin/python3}" \
  "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py"
# (no exec — so the trap runs and Song Forge comes back when you quit)
