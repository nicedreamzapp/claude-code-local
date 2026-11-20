#!/bin/bash
# HQ Cloud (was Divine Tribe HQ Free) — YOUR terminal for running the business, on a free
# cloud model. Double-click to launch.
#
# Runs on your own agent engine (../agent/agent.py), the same one behind Local AI
# and DeepSeek V4 Flash — no Claude Code, no Anthropic CLI, no telemetry. The
# engine's HTTP backend speaks the plain Messages protocol, which is exactly what
# OpenRouter serves, so the only thing that comes from Anthropic here is the
# wire format. Free = 1,000 requests/day on this key ($10 credit on file), resets 5pm PT.

set -a; . "$HOME/.config/free-api/keys.env"; set +a
cd "$HOME/Desktop/PROJECTS/ineedhemp website" || cd "$HOME"
printf '\033]0;HQ Cloud Free\007'
echo "  HQ ☁ Free · ineedhemp website"

# Model is chosen LIVE at every launch by pick_free_model.py: best currently-free,
# tool-capable, >=128K-ctx model on OpenRouter. Pin one with FREE_MODEL=<id> to skip.
export FREE_HARNESS=0
if [ -n "$FREE_MODEL" ]; then
  MODEL="$FREE_MODEL"; echo "  ★ $MODEL (pinned)"
else
  MODEL="$(python3 "$HOME/.config/free-api/pick_free_model.py")"
fi
[ -n "$MODEL" ] || { echo "  no free model answered — try again later."; read -n 1; exit 1; }

# The engine takes ONE system-prompt file, so the business knowledge and the
# Mac corrections get concatenated into one. mac-guardrails.md goes LAST so its
# "these override anything in CLAUDE.md that contradicts them" actually holds.
PROMPT="$HOME/.config/free-api/hq-free-prompt.md"
# 2026-10-16: no more Claude's rulebook here. The engine loads our own rules
# (agent/house.md + agent/hq-rules.md) for every model; only the Mac guardrails ride along.
# (the old mac-guardrails text was folded into hq-rules.md; nothing extra rides along now)
: > "$PROMPT"

CTX="$(python3 -c "import json;print(json.load(open('$HOME/.config/free-api/free_model_state.json'))['ctx'])" 2>/dev/null || echo 200000)"

export AGENT_TITLE="HQ Cloud Free"
export AGENT_NO_BANNER=1
export AGENT_MODEL="$MODEL"
export AGENT_BACKEND="http"
export AGENT_BASE_URL="https://openrouter.ai/api"
export AGENT_AUTH_TOKEN="$OPENROUTER_API_KEY"
export AGENT_WHERE="on OpenRouter's free tier, reached over the network"
export AGENT_PROMPT_FILE="$PROMPT"
export AGENT_CTX_LIMIT="$CTX"
export AGENT_TEMP="0"

# The mlx-server Python, not Homebrew's: the HQ toolbox needs requests and
# websocket-client (browser tools), which only that environment has (2026-10-16).
exec "$HOME/.local/mlx-server/bin/python3" "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py"
