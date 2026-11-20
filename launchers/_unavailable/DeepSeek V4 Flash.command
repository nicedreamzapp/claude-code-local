#!/bin/bash
# DeepSeek V4 Flash — YOUR terminal, running DeepSeek V4 Flash (284B MoE, local GGUF).
# Double-click to launch. Same agent engine as Qwen 3.8 Heretic (../agent/agent.py),
# same firm knowledge; the model serves from ds4-server on :8000 (mmap'd ~87 GB).
#
# Like the Qwen launcher: it needs the memory Song Forge holds, so it pauses Song Forge
# on start and puts it back when you quit (or close the window). It also stops its own
# ds4-server on exit so the 87 GB isn't left resident.

set -u
PLIST="$HOME/Library/LaunchAgents/com.nicedreamz.songforge-m5-stack.plist"
FORGE_STOPPED=0

stop_ds4() {
  p=$(lsof -nP -iTCP:8000 -sTCP:LISTEN -t 2>/dev/null | head -1)
  [ -n "$p" ] && kill "$p" 2>/dev/null && echo "  DeepSeek server stopped."
}
restore_forge() {
  stop_ds4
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
  launchctl bootout "gui/$(id -u)/com.nicedreamz.songforge-m5-stack" 2>/dev/null
  for port in 8001 8767 9420; do
    p=$(lsof -nP -iTCP:$port -sTCP:LISTEN -t 2>/dev/null | head -1)
    [ -n "$p" ] && kill "$p" 2>/dev/null
  done
  FORGE_STOPPED=1
  sleep 3

  # Backstop for closing the WINDOW (skips the trap): a nohup'd guardian watches this
  # launcher's pid and, when it dies by any means, stops ds4-server and brings Song
  # Forge back — only if it's actually down, so it won't double-start.
  LAUNCHER_PID=$$
  UID_NUM=$(id -u)
  nohup bash -c '
    while kill -0 '"$LAUNCHER_PID"' 2>/dev/null; do sleep 2; done
    sleep 2
    p=$(lsof -nP -iTCP:8000 -sTCP:LISTEN -t 2>/dev/null | head -1); [ -n "$p" ] && kill "$p" 2>/dev/null
    if ! curl -s -m 3 http://127.0.0.1:8767/api/status >/dev/null 2>&1; then
      launchctl bootstrap "gui/'"$UID_NUM"'" "'"$PLIST"'" 2>/dev/null \
        || launchctl load "'"$PLIST"'" 2>/dev/null
      launchctl start com.nicedreamz.songforge-m5-stack 2>/dev/null
    fi
  ' >/dev/null 2>&1 &
  disown
fi

cd "$HOME/Desktop/PROJECTS/ineedhemp website" 2>/dev/null || cd "$HOME"
printf '\033]0;DeepSeek V4 Flash\007'

if ! lsof -i :8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "  starting DeepSeek V4 Flash server (:8000)..."
  "$HOME/.local/bin/ds4-server-up" || { echo "  could not start ds4-server — see /tmp/ds4-server.log"; read -n 1; exit 1; }
fi

FIRM_KNOWLEDGE="$HOME/Desktop/PROJECTS/Local AI Setup/agent/firm-knowledge.md"
cp "$HOME/Desktop/PROJECTS/ineedhemp website/CLAUDE.md" "$FIRM_KNOWLEDGE" 2>/dev/null
export AGENT_TITLE="DeepSeek V4 Flash"
export AGENT_MODEL="deepseek-v4-flash"
export AGENT_BACKEND="http"
export AGENT_BASE_URL="http://127.0.0.1:8000"
export AGENT_AUTH_TOKEN="dsv4-local"
export AGENT_PROMPT_FILE="$FIRM_KNOWLEDGE"
export AGENT_TEMP="0"

echo "  loading the model (first turn after a cold start is slow, then it's warm)..."
python3 "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py"
# (no exec — so the trap runs and Song Forge comes back when you quit)
