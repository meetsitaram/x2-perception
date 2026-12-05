#!/usr/bin/env bash
# Gate for chain C_d (acp2): waits until the main run M_main_1gpu has exited by itself ("train exit" in progress.log, no trainer process),
# the export of 37,000 is finished (pair DONE or .fail) and nvidia-smi lists no compute app; then starts the chain (tmux studCd_train)
# and its watcher (tmux studCd_watch). Never stops the main run. ALERT after 4 h of waiting.
B=/mnt/filesystem-g4/tracks/acp; M=$B/runs/M_main_1gpu; P=$B/eval/pair_M_main_1gpu_037000; K=$B/students/kit_C; R=$B/runs/student_Cd_1gpu
mkdir -p $R; L=$R/gate.log; t0=$(date +%s)
N0=$(grep -c "train exit" $M/progress.log)   # "train exit" lines already there (36,000 segment, 22:46 UTC); wait for a new one + run_v2.sh's DONE / FAILED
echo "$(date -u +%F_%TZ) gate start" >> $L
while :; do
  ex=$( [ $(grep -c "train exit" $M/progress.log) -gt $N0 ] && grep "train exit" $M/progress.log | tail -1 ); tr=$(pgrep -f "acp.train --data $M/" | head -1)
  { [ -f $M/DONE ] || [ -f $M/FAILED ]; } || ex=""
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  pd=$( { [ -f $P/DONE ] && echo DONE; } || { [ -f $P/.fail ] && echo FAIL; } || echo wait)
  if [ -n "$ex" ] && [ -z "$tr" ] && [ "$apps" = 0 ] && [ "$pd" != wait ]; then
    echo "$(date -u +%F_%TZ) gate open: '$ex' | export 37000 $pd | compute apps 0" >> $L
    tmux new -d -s studCd_train "bash $K/run_Cd.sh >> $R/run_Cd.out 2>&1"
    tmux new -d -s studCd_watch "bash $K/watch_Cd.sh"
    echo "$(date -u +%F_%TZ) started tmux studCd_train + studCd_watch" >> $L; exit 0
  fi
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && [ ! -f $R/ALERT ] && echo "$(date -u +%F_%TZ) ALERT gate waiting 4 h: exit='$ex' trainer='$tr' apps=$apps export=$pd" | tee -a $L > $R/ALERT
  sleep 60
done
