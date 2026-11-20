#!/bin/bash
# Bolt — Nemotron-3.5 Bolt 74B-A9B (our 8-bit MLX build, text + vision) with the
# full HQ toolbox, same agent engine and window as Gemma 4.
#
# 2026-10-16: Bolt needs its own venv (~/.local/mlx-vlm-bolt) because stock
# mlx_vlm has no nemotron_h_omni; that venv carries the port from ~/bolt-work.
# Tool calls use Bolt's own chat-template format (AGENT_DIALECT=native). The
# prompted XML format made it skip the tool and invent an answer.

source "$HOME/Desktop/PROJECTS/Local AI Setup/launchers/lib/local-common.sh"
pause_songforge_while_running

cd "$HOME/Desktop/PROJECTS/ineedhemp website" 2>/dev/null || cd "$HOME"
export AGENT_TITLE="Bolt Uncensored"
export AGENT_MODEL="$HOME/bolt-work/Bolt-74B-A9B-abliterated-MLX-8bit"
export AGENT_BACKEND="mlx"
export AGENT_DIALECT="native"
# forge_guard caps any non-Song-Forge seat near 50GB; Bolt really uses ~75GB,
# which forge_guard charges but never kills. Song Forge is paused above.
export AGENT_LEASE_NAME="agent-bolt-abl"
export AGENT_LEASE_GB="48"
# Bolt answered "what time is it" from its training memory instead of running date.
export AGENT_PROMPT_FILE="$HOME/Desktop/PROJECTS/Local AI Setup/agent/bolt-notes.md"
export AGENT_TEMP="0"
# With reasoning off Bolt skipped tools on 1 of 4 test questions; with it on, 4 of 4.
# agent.py keeps the reasoning itself off the screen.
export AGENT_THINKING="low"
exec "$HOME/.local/mlx-vlm-bolt/bin/python" \
  "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py" "$@"
