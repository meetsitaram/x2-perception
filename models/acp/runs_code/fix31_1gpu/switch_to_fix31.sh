#!/bin/bash
# Switch the node from smpf_1gpu r10 to fix31_1gpu (padded ring) (2026-12-02; user via the coordinator: "Start from 31k baseline").
# 1 refuses unless the ring tests are green (same check as launch.sh); 2 stops smpf's watchers first (r10 watcher, checkpoint report, export
# watcher: their tmux sessions) so nothing restarts or rolls back the run; 3 stops the smpf trainer with TERM to its own PID (never pkill -f),
# waits for it to exit, removes its tmux session; all checkpoints and logs stay; 4 checks the GPU is free; 5 bash launch.sh (ring flags).
N=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu; SM=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; S=$N/fix31_build/tests_summary_flags_fix31_ring.txt
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $N/progress.log; }
[ -f $N/fix31_build/DONE_flags_fix31_ring ] && grep -q "^DONE" $S || { log "switch refused: ring tests not finished"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_off=NO|FAIL" $S && { log "switch refused: a ring test failed"; exit 3; }
for s in smpf_r10w smpf_ckpt smpf_export; do tmux has-session -t $s 2>/dev/null && { tmux kill-session -t $s; log "switch: stopped smpf watcher tmux $s"; }; done
PID=$(pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train --data .* --run $SM " | head -1)
if [ -n "$PID" ]; then
  IT=$(python3 -c "import json;print(json.load(open('$SM/hb.json')).get('iteration'))" 2>/dev/null)
  kill -TERM $PID; log "switch: TERM to smpf trainer PID $PID (heartbeat iteration $IT)"
  for i in $(seq 1 90); do kill -0 $PID 2>/dev/null || break; sleep 2; done
  kill -0 $PID 2>/dev/null && { log "switch: smpf trainer PID $PID still alive after 180 s; stopping here"; exit 2; }
fi
tmux has-session -t smpf_train 2>/dev/null && tmux kill-session -t smpf_train
# backup (user 2026-12-02): new smpf checkpoints since 36,500 and the final latest.pt into backups/smpf_1gpu_20261202/ckpt (no overwrite)
BKD=/mnt/filesystem-g4/tracks/acp/backups/smpf_1gpu_20261202/ckpt
if [ -d $BKD ]; then
  chmod u+w $BKD; NEW=""
  for c in $SM/ckpt_*.pt; do i=$((10#$(basename $c .pt | sed "s/ckpt_//"))); [ $i -gt 36500 ] && [ ! -e $BKD/$(basename $c) ] && { cp -n $c $BKD/; NEW="$NEW $(basename $c)"; }; done
  if [ -f $SM/latest.pt ]; then
    if [ -e $BKD/latest.pt ] && ! cmp -s $SM/latest.pt $BKD/latest.pt; then cp -n $SM/latest.pt $BKD/latest_final.pt; NEW="$NEW latest_final.pt"; else cp -n $SM/latest.pt $BKD/latest.pt; fi
  fi
  ( cd $BKD && chmod u+w SHA256SUMS 2>/dev/null; sha256sum *.pt > SHA256SUMS )
  chmod a-w $BKD/*.pt $BKD/SHA256SUMS; chmod a-w $BKD
  log "switch: smpf backup updated in backups/smpf_1gpu_20261202/ckpt:${NEW:- nothing new}"
else
  log "switch: backup dir $BKD missing - not launching"; exit 4
fi
for i in $(seq 1 15); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 2; done
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "switch: GPU still busy; not launching"; exit 2; }
log "switch: smpf stopped (last checkpoint $(ls $SM/ckpt_*.pt | tail -1 | xargs basename)), GPU free; launching fix31 ring"
bash $N/launch.sh $N/flags_fix31_ring.env
