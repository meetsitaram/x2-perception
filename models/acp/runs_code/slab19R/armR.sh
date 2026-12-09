#!/bin/bash
# waits for the slab19R gates (gateR.status), then launchR.sh DRY + real. touch DISARM to stop. Status in launch.log / gateR.status.
B=/mnt/filesystem-g4/tracks/acp; R=$B/dev/slab19R
while :; do
  [ -f $R/DISARM ] && { echo "$(date -u +%FT%TZ) disarmed" >> $R/launch.log; exit 0; }
  grep -q "FAILED" $R/gateR.status && { echo "$(date -u +%FT%TZ) gate FAILED: not launched" >> $R/launch.log; exit 3; }
  [ -f $R/GATER_OK ] && [ -f $R/SMOKER_OK ] && ! pgrep -u 1001 -f "torchrun" >/dev/null && break
  sleep 10
done
sleep 15
DRY=1 bash $R/launchR.sh && bash $R/launchR.sh
