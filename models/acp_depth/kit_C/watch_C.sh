#!/usr/bin/env bash
# Watcher for the student DAgger run (acp2): every 10 min one line in $R/watch.log (UTC, GPU util / memory, last status line,
# newest log size); ALERT line + $R/ALERT file when nothing (status / collect / train logs) changed for 3 h, or on FAILED.
R=/mnt/filesystem-g4/tracks/acp/runs/student_C_1gpu
while true; do
  g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr -d ' ')
  s=$(tail -1 $R/status.txt 2>/dev/null | cut -c1-160)
  f=$(ls -t $R/*.log $R/status.txt 2>/dev/null | head -1); age=$(( $(date +%s) - $(stat -c %Y $f 2>/dev/null || date +%s) ))
  echo "$(date -u +%F_%TZ) gpu $g | newest $(basename $f) ${age}s old | $s" >> $R/watch.log
  if grep -q FAILED $R/status.txt 2>/dev/null || [ $age -gt 10800 ]; then echo "$(date -u +%F_%TZ) ALERT: $s (newest file ${age}s old)" | tee -a $R/watch.log > $R/ALERT; fi
  grep -q "DONE$" $R/status.txt 2>/dev/null && { echo "$(date -u +%F_%TZ) run DONE, watcher exits" >> $R/watch.log; exit 0; }
  sleep 600
done
