#!/bin/bash
# Start the scoreboard (args pass through to run.py) only once the life-model training run is fully gone
# (run.sh, train_full.py, watch.sh) and has stayed gone for 10 minutes, so a
# wrapper retry or a follow-on stage never gets elbowed off the GPU. Gives up
# after 24 h. Matt 11/19 3:28a: "Auto after training".
cd "$(dirname "$0")/.."
deadline=$(( $(date +%s) + 86400 ))
clear_since=0
while :; do
  now=$(date +%s)
  [ "$now" -gt "$deadline" ] && { echo "[$(date +%T)] training still running after 24h; giving up"; exit 1; }
  busy=$(python3 -c "import sys;sys.path.insert(0,'scoreboard');import run;print(len(run.other_gpu_jobs()))")
  if pgrep -f "life-model/runs/" >/dev/null || [ "$busy" != 0 ]; then
    clear_since=0
  elif [ "$clear_since" = 0 ]; then
    clear_since=$now; echo "[$(date +%T)] machine clear (training gone, no other big job or lease); waiting 10 min to be sure"
  elif [ $(( now - clear_since )) -ge 600 ]; then
    break
  fi
  sleep 60
done
echo "[$(date +%T)] starting scoreboard"
[ $# -eq 0 ] && set -- --suite easy
exec python3 -u scoreboard/run.py --lease-wait 7200 "$@"
