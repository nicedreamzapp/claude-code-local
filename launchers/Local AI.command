#!/bin/bash
# Local AI — YOUR terminal for local-AI work (models, inference, voice,
# talking-head, mesh nodes). Double-click to launch.
#
# Runs on your own agent engine (../agent/agent.py) with your best local
# brain, Qwen3.8-27B Heretic (full bf16). No cloud, no billing — this used
# to open a cloud session; now it's fully yours and fully local.
#
# Focused on the local-AI stack, NOT the business — no firm knowledge loaded.

# Same 55GB model as Qwen 3.8 Heretic: pause Song Forge (after any customer
# song finishes) so the two never fight over memory. It comes back on close.
source "$HOME/Desktop/PROJECTS/Local AI Setup/launchers/lib/local-common.sh"
pause_songforge_while_running

cd "$HOME/Desktop/PROJECTS/Local AI Setup" 2>/dev/null || cd "$HOME"

export AGENT_TITLE="Local AI"
export AGENT_MODEL="/Users/dtribe/.cache/huggingface/hub/Qwen4-35B-A3B-FP8-MLX-mxfp8"   # 12/09: Qwen4 via localone (agent.py routes it)
export AGENT_BACKEND="mlx"
export AGENT_DIALECT="native"
export AGENT_LEASE_NAME="agent-localai"
# The memory guard never grants more than ~50GB to a non-Song-Forge job, so 56
# hung for 10 minutes and failed. 48 matches Qwen 3.8 Heretic.
export AGENT_LEASE_GB="48"
export AGENT_TEMP="0"

exec "${AGENT_PYTHON:-$HOME/.local/mlx-server/bin/python3}" \
  "$HOME/Desktop/PROJECTS/Local AI Setup/agent/agent.py"
