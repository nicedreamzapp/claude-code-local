#!/bin/bash
# Nightly scoreboard (launchd com.nicedreamz.ccl-scoreboard, 04:00): easy then
# hard suite, each only once the M5 is clear (after_training.sh), then the
# failure dataset is re-exported. Logs: scoreboard/results/nightly-<date>.log
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
LOG="scoreboard/results/nightly-$(date +%F).log"
mkdir -p scoreboard/results
{
  echo "[$(date +%T)] nightly start"
  scoreboard/after_training.sh --suite easy
  scoreboard/after_training.sh --suite hard
  python3 scoreboard/export_dataset.py
  echo "[$(date +%T)] nightly done"
} >> "$LOG" 2>&1
