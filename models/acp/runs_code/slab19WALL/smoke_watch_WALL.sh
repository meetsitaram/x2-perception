#!/bin/bash
# slab19WALL2 smoke = the run's own first 32 metrics rows of THIS start (coordinator 2026-12-08; no separate smoke launch).
# smoke_check_SA.py (the main run's checker: judges only this start, goal/level/* NaNs skipped) + wall checks (smoke_check_WALL.py --live).
# Fail: stop the run (tmux <ses>_train, acp.train), touch ALERT_WALL. Usage: bash smoke_watch_WALL.sh <run dir> <wall|control>
N=${1:?run}; ARM=${2:?arm}; E=/mnt/filesystem-g4/tracks/acp/dev/slab19WALL2; PY=$HOME/acp_env/bin/python; ST=$E/smoke_$(basename $N).status
SES=$(basename $N); SES=${SES%_1gpu}; SW=$(cat $N/START_IT)
st(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
stop(){ st "SMOKE FAILED ($1): stopping $SES"; touch $E/ALERT_WALL; tmux kill-session -t ${SES}_train 2>/dev/null; sleep 5
  for p in $(pgrep -f "[a]cp.train --data $N/"); do kill -TERM $p; done; exit 4; }
t0=$(date +%s); n0=$(grep -c "" $N/metrics.jsonl 2>/dev/null || echo 0); st "watching from $n0 rows (start $SW)"
while :; do
  [ $(grep -c "" $N/metrics.jsonl 2>/dev/null || echo 0) -ge $((n0 + 32)) ] && break
  [ -f $N/FAILED ] && stop "run FAILED: $(tail -n 2 $N/progress.log | tr '\n' ' ')"
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && stop "no 32 rows after 4 h"
  sleep 60
done
$PY $E/smoke_check_SA.py $N $SW 0,3,7 > $N/smoke_check_SA.txt 2>&1 || stop "smoke_check_SA: $(tail -n 1 $N/smoke_check_SA.txt)"
$PY $E/smoke_check_WALL.py $N $ARM --live > $N/smoke_check_WALL.txt 2>&1 || stop "smoke_check_WALL: $(grep FAIL $N/smoke_check_WALL.txt | head -3 | tr '\n' ' ')"
touch $E/SMOKE_${ARM}_OK; st "SMOKE OK: $(grep -E 'last row' $N/smoke_check_SA.txt | cut -c1-300) | $(grep -c '^ok' $N/smoke_check_WALL.txt) wall checks ok"
