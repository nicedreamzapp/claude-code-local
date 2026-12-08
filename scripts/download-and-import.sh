#!/bin/bash
# Download a model from the lineup directly into the MLX virtualenv.
#
# Usage:
#   bash scripts/download-and-import.sh                  # default Gemma 4 31B
#   bash scripts/download-and-import.sh daisy            # DaisyRose 27B, 8-bit (our pick)
#   bash scripts/download-and-import.sh daisy-bf16       # DaisyRose 27B, full bf16 (what we run)
#   bash scripts/download-and-import.sh daisy-4bit       # DaisyRose 27B, 4-bit (32 GB Macs)
#   bash scripts/download-and-import.sh inkling          # Inkling 2 Mini (Thinking Machines)
#   bash scripts/download-and-import.sh qwen4            # Qwen 4 35B-A3B MoE, 4-bit
#   bash scripts/download-and-import.sh qwen             # Qwen 3.8 27B, 8-bit
#   bash scripts/download-and-import.sh gemma12          # Gemma 4 12B
#   bash scripts/download-and-import.sh hermes           # Hermes 4 14B (text only, 4-bit)
#   bash scripts/download-and-import.sh small            # small-Mac tier for this Mac (8/16 GB)
#   bash scripts/download-and-import.sh llama            # Llama 3.3 70B (older, kept for existing users)
#   MLX_MODEL=<hf-id> bash scripts/download-and-import.sh

set -e

MLX_PYTHON="${MLX_PYTHON:-$HOME/.local/mlx-server/bin/python3}"

if [ ! -x "$MLX_PYTHON" ]; then
  echo "ERROR: MLX virtualenv not found at $MLX_PYTHON"
  echo "Run setup.sh first."
  exit 1
fi

# Vision builds whose architecture mlx-lm can't load (the server runs them
# through mlx-vlm) are only downloaded into the Hugging Face cache.
FETCH_ONLY=0

case "${1:-}" in
  daisy|daisyrose)
    # RadixArk's DaisyRose 27B, an RL fine-tune of Qwen 3.8 27B. Our pick.
    # https://huggingface.co/RadixArk/DaisyRose-27B
    MODEL="${MLX_MODEL:-netprojects/DaisyRose-27B-MLX-8bit}"
    LABEL="DaisyRose 27B, 8-bit (~30 GB, 64 GB Macs)"
    FETCH_ONLY=1
    ;;
  daisy-bf16|daisyrose-bf16)
    MODEL="${MLX_MODEL:-netprojects/DaisyRose-27B-MLX-bf16}"
    LABEL="DaisyRose 27B, bf16 (~56 GB, 96 GB Macs)"
    FETCH_ONLY=1
    ;;
  daisy-4bit|daisyrose-4bit)
    MODEL="${MLX_MODEL:-mlx-community/DaisyRose-27B-4bit}"
    LABEL="DaisyRose 27B, 4-bit (~16 GB, 32 GB Macs)"
    FETCH_ONLY=1
    ;;
  inkling|inkling2|inkling-mini)
    # https://huggingface.co/thinkingmachines/Inkling-2-Mini
    MODEL="${MLX_MODEL:-lmstudio-community/Inkling-2-Mini-MLX-8bit}"
    LABEL="Inkling 2 Mini, 8-bit (~18 GB, 32 GB Macs)"
    FETCH_ONLY=1
    ;;
  qwen4|qwen4-35b|35b)
    # https://huggingface.co/Qwen/Qwen4-35B-A3B
    MODEL="${MLX_MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
    LABEL="Qwen 4 35B-A3B MoE, 4-bit (~32 GB, 64 GB Macs)"
    FETCH_ONLY=1
    ;;
  qwen|qwen38|27b)
    # https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-8bit
    MODEL="${MLX_MODEL:-lmstudio-community/Qwen3.8-27B-MLX-8bit}"
    LABEL="Qwen 3.8 27B, 8-bit (~29 GB, 96 GB Macs)"
    ;;
  gemma12|12b)
    MODEL="${MLX_MODEL:-divinetribe/gemma-4-12B-it-abliterated-4bit-mlx-text}"
    LABEL="Gemma 4 12B Abliterated, 4-bit (~11 GB)"
    ;;
  hermes|14b)
    MODEL="${MLX_MODEL:-divinetribe/Hermes-4-14B-abliterated-4bit-mlx}"
    LABEL="Hermes 4 14B Abliterated, 4-bit (~8 GB, 16 GB Macs)"
    ;;
  small|tier|small-mac)
    # The small-Mac tier for this Mac (scripts/mac-tier.sh). Vision models, so
    # they go to a flat folder with every file (processor configs included).
    source "$(cd "$(dirname "$0")" && pwd)/mac-tier.sh"
    if [ "$CCL_TIER" = "none" ]; then
      echo "This Mac has 32 GB or more; no small-Mac tier. Force one: CCL_TIER=16gb $0 small"
      exit 1
    fi
    echo "=== Downloading $CCL_MODEL_LABEL ($CCL_TIER tier) ==="
    "$MLX_PYTHON" -c "import mlx_vlm" 2>/dev/null || "$MLX_PYTHON" -m pip install --quiet mlx-vlm
    "$MLX_PYTHON" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$CCL_MODEL_ID", local_dir="$CCL_MODEL_DIR")
print("Done.")
PY
    echo ""
    echo "=== DONE! Double-click launchers/Small Mac.command"
    exit 0
    ;;
  llama|llama70|70b)
    # Older model, no current measurements. Kept so existing setups keep working.
    MODEL="${MLX_MODEL:-divinetribe/Llama-3.3-70B-Instruct-abliterated-8bit-mlx}"
    LABEL="Llama 3.3 70B Abliterated, 8-bit (older, ~75 GB)"
    ;;
  gemma|gemma31|31b|"")
    # Our own abliterated MLX upload:
    #   https://huggingface.co/divinetribe/gemma-4-31b-it-abliterated-4bit-mlx
    MODEL="${MLX_MODEL:-divinetribe/gemma-4-31b-it-abliterated-4bit-mlx}"
    LABEL="Gemma 4 31B Abliterated, 4-bit (~18 GB)"
    ;;
  *)
    MODEL="$1"
    LABEL="$1"
    ;;
esac

echo "=== Downloading $LABEL ==="
echo "    HuggingFace ID: $MODEL"
echo ""

if [ "$FETCH_ONLY" = "1" ]; then
  "$MLX_PYTHON" -c "import mlx_vlm" 2>/dev/null || "$MLX_PYTHON" -m pip install --quiet --upgrade mlx-vlm
  "$MLX_PYTHON" - <<PY
from huggingface_hub import snapshot_download
print("Downloading $MODEL ...")
snapshot_download("$MODEL")
print("Done.")
PY
  echo ""
  echo "=== DONE! Start the server with:"
  echo "    MLX_MODEL=$MODEL bash scripts/start-mlx-server.sh"
  exit 0
fi

"$MLX_PYTHON" - <<PY
from mlx_lm.utils import load
print("Downloading + loading $MODEL ...")
load("$MODEL")
print("Done.")
PY

echo ""
echo "=== DONE! Start the server with:"
echo "    MLX_MODEL=$MODEL bash scripts/start-mlx-server.sh"
