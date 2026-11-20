#!/bin/bash
# Narrative Gemma — Matt's own terminal agent with auto-narration.
# Double-click to launch.
#
# Gemma 4 31B Abliterated (full bf16 with vision, ~62GB) loaded directly into the shared agent
# engine; every final answer is spoken aloud through ~/.local/bin/speak
# (AGENT_SPEAK=1 — narration is done in code now, not by prompt rules).
# Hands-free dictation binds to this window (Ghostty or Terminal) if available.

clear
echo ""
echo "  → NARRATIVE GEMMA — local AI with auto-narration"
echo "  → Gemma 4 31B Abliterated · full precision · vision"
echo "  → Every response spoken aloud via ~/.local/bin/speak"
echo ""

# ── Bind hands-free dictation to THIS window ──────────────────────────
DICT_DIR="$HOME/NarrateClaude/dictation"
DICT="$DICT_DIR/bin/dictation"
STATE_DIR="$DICT_DIR/state"
if [ -x "$DICT" ]; then
  "$DICT" stop >/dev/null 2>&1 || true
  BOUND=""
  if [ -x "$DICT_DIR/bin/bound-window" ]; then
    BOUND=$("$DICT_DIR/bin/bound-window" bind-self 2>/dev/null || true)
  fi
  if [ -n "$BOUND" ]; then
    NARRATE_DICTATION_LAUNCHER="Narrative Gemma.command" \
      "$DICT" start >/dev/null 2>&1 || \
      echo "  ⚠ dictation listener failed to start — see $STATE_DIR/dictation.log.stderr"
  else
    echo "  ⚠ couldn't find this window — voice mode disabled this session"
  fi
fi

source "$HOME/Desktop/PROJECTS/Local AI Setup/launchers/lib/local-common.sh"
pause_songforge_while_running

cd "$HOME/Desktop/PROJECTS/Local AI Setup/NarrativeGemma" 2>/dev/null || cd "$HOME"

export AGENT_TITLE="Narrative Gemma 4"
export AGENT_MODEL="${MLX_MODEL:-$GEMMA4_VL_MODEL}"
export AGENT_BACKEND="mlx"
export AGENT_DIALECT="prompted"
export AGENT_LEASE_NAME="agent-gemma4"
# forge_guard caps non-Song-Forge seats near 50GB; Song Forge is paused above.
export AGENT_LEASE_GB="48"
export AGENT_SPEAK=1
# Eval-proven addendum (12/12 vs 11/12 baseline): Gemma writes files via
# shell echo if allowed, and sh echo eats backslashes. See agent/prompts/.
export AGENT_PROMPT_FILE="$HOME/Desktop/PROJECTS/Local AI Setup/agent/prompts/gemma4.md"

exec "${AGENT_PYTHON:-$HOME/.local/mlx-server/bin/python3}" \
  "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py"
