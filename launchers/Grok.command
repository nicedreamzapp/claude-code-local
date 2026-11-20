#!/bin/bash
echo "  Grok was removed for good on 10/21 (Matt: waste of money). Nothing to launch."; exit 1
# Grok — xAI's Grok with the full HQ toolbox (2026-10-16).
#
# Before this, Grok lived in Moonstone as a talk-only "api" chat whose system
# prompt literally told it "you have no tools, suggest he ask the Claude
# session". Now it runs inside the same agent engine as Gemma and Qwen: Bash,
# files, Brave, inbox, orders, ledger, memory, web, the house rules. xAI's API
# speaks the Anthropic messages format with tool calls, so the http backend
# talks to it directly. Pay per token on Matt's xAI account.
set -u
cd "$HOME/Desktop/PROJECTS/ineedhemp website" 2>/dev/null || cd "$HOME"
# key comes from the business .env inside this script, never on a command line
XAI_API_KEY="$(grep -E '^XAI_API_KEY=' "$HOME/Desktop/PROJECTS/ineedhemp website/.env" | head -1 | cut -d= -f2- | tr -d '"'"'"' ')"
[ -n "$XAI_API_KEY" ] || { echo "  no XAI_API_KEY in the business .env"; exit 1; }
export AGENT_TITLE="Grok"
export AGENT_MODEL="${GROK_MODEL:-grok-4.7}"
export AGENT_BACKEND="http"
export AGENT_BASE_URL="https://api.x.ai"
export AGENT_AUTH_TOKEN="$XAI_API_KEY"
export AGENT_WHERE="on xAI's API, reached over the network"
export AGENT_CTX_LIMIT="256000"
export AGENT_LEASE_GB="0"
exec "$HOME/.local/mlx-server/bin/python3" "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py" "$@"
