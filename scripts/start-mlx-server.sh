#!/bin/bash
# MLX Native Anthropic Server — start helper
# Speaks the Anthropic Messages API directly. No proxy. No translation layer.
#
# Usage:
#   bash scripts/start-mlx-server.sh                              # default Gemma 4 31B
#   MLX_MODEL=mlx-community/Qwen3.5-122B-A10B-4bit bash scripts/start-mlx-server.sh
#   bash scripts/start-mlx-server.sh mlx-community/Llama-3.3-70B-Instruct-abliterated-8bit

MODEL="${1:-${MLX_MODEL:-$HOME/.cache/huggingface/hub/models--donedynamics--Qwen3.8-27B-heretic-VL-MLX-bf16/snapshots/71c53db66b6a7ad02b6fa29b618e9cb02e2bf43a}}"
PORT="${MLX_PORT:-4000}"
PYTHON="${MLX_PYTHON:-$HOME/.local/mlx-server/bin/python3}"
SERVER="${MLX_SERVER:-$HOME/.local/mlx-native-server/server.py}"

echo "Starting MLX Native Anthropic Server"
echo "  model: $MODEL"
echo "  port:  $PORT"

MLX_MODEL="$MODEL" MLX_PORT="$PORT" exec "$PYTHON" "$SERVER"
