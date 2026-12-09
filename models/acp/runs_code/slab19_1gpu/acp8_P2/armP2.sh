#!/bin/bash
# acp8 arm for slab19P2_8gpu (user approved this run, 2026-12-06). Waits for slab19D_8gpu DONE (refuses on FAILED) and free GPUs, then:
#  1. node smoke smoke8P2.sh (8 ranks, 40 its, planner trained) -> SMOKE8P2_OK
#  2. the start pick: eval/out/slab19D/BEST as it stands at launch (forwarded by the desktop unit slab19P2-forward as BEST_PARTIAL, or
#     START_PICK if BEST already covers every pair; coordinator 2026-12-07: do not wait for the late pairs' scores)
#  3. launchP2.sh DRY=1, then for real.
# Usage (acp8): sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home tmux new -d -s slab19P2_arm "bash $P/armP2.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2; DR=$B/runs/slab19D_8gpu; ST=$P/chain.status
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
say "armP2: waiting for slab19D_8gpu DONE (then GPUs free, smoke8P2, start pick, launch)"
while [ ! -f $DR/DONE ]; do [ -f $DR/FAILED ] && { say "REFUSED: slab19D_8gpu FAILED"; exit 1; }; [ -f $P/DISARM ] && { say "disarmed ($P/DISARM)"; exit 0; }; sleep 30; done
T0=$(date +%s); say "slab19D_8gpu DONE seen"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; do sleep 10; done
until [ -f $P/GATEP2_OK ]; do                                      # the node gate may still be running (CPU, the node was saturated)
  tail -1 $P/gateP2.status | grep -q FAILED && { say "REFUSED: node gate FAILED: $(tail -1 $P/gateP2.status)"; exit 7; }
  tmux has-session -t slab19P2_gate 2>/dev/null || [ -f $P/GATEP2_OK ] || { say "REFUSED: no GATEP2_OK and the gate is not running"; exit 7; }
  sleep 30; done
if [ ! -f $P/SMOKE8P2_OK ]; then bash $P/smoke8P2.sh || { say "REFUSED: smoke8P2 failed"; exit 7; }; fi
while :; do                                                       # the desktop checks (forwarded): flags-off hash, desktop smoke, label test
  [ -f $P/DESKTOP_FAILED ] && { say "REFUSED: desktop check failed: $(cat $P/DESKTOP_FAILED)"; exit 7; }
  ok=1; for f in HASH_OK DESKTOP_SMOKE_OK LABELS_OK; do [ -f $P/$f ] || ok=0; done; [ $ok = 1 ] && break
  [ $(( $(date +%s) - T0 )) -ge ${PICK_WAIT_S:-9000} ] && { say "REFUSED: desktop checks missing after ${PICK_WAIT_S:-9000} s"; exit 7; }
  sleep 30
done
# start pick (coordinator 2026-12-07: use BEST as it stands at launch time, do not wait for the late pairs' scores)
if [ -f $P/START_PICK ]; then IT=$(awk '{print $1}' $P/START_PICK); KIND="$(cat $P/START_PICK)"
elif [ -f $P/BEST_PARTIAL ]; then IT=$(awk '{print $1}' $P/BEST_PARTIAL); KIND="BEST as it stands at launch: $(cat $P/BEST_PARTIAL)"; cp $P/BEST_PARTIAL $P/START_PICK
else say "REFUSED: no START_PICK / BEST_PARTIAL from the desktop forwarder"; exit 8; fi
say "start pick: $KIND"
START_IT=$IT DRY=1 bash $P/launchP2.sh >> $ST 2>&1 || { say "REFUSED: launchP2 dry run failed"; exit 5; }
START_IT=$IT bash $P/launchP2.sh >> $ST 2>&1 && say "launched slab19P2_8gpu from $IT" || say "FAILED: launchP2"
