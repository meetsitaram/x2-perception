#!/bin/bash
# acp8 (uid 1001, tmux slab19P2b_smoke): after the 21:13 UTC false alarm, the smoke of the restarted slab19P2b_8gpu: wait for it >= START + 35,
# smoke_check_SA.py (goal/level NaN excluded); fail -> stop P2b, plain P2 as slab19P2c_8gpu from the same checkpoint (launchP2b.sh PLAIN=1)
# + ALERT_P2B; then the second check at the first latest.pt rewrite.
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2b; N=$B/runs/slab19P2b_8gpu; ST=$P/switch.status; PY=$HOME/acp_env/bin/python; SW=$(cat $N/START_IT)
st(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
cd /tmp; t0=$(date +%s); n0=${N0:-$(grep -c "" $N/metrics.jsonl 2>/dev/null || echo 0)}   # rows of the stopped first start
fallback(){ st "SMOKE FAILED ($1) -> stop P2b, plain P2 (slab19P2c_8gpu) from $SW"; touch $P/ALERT_P2B
  pkill -TERM -f "torchrun.*nproc_per_node 8"; sleep 60; pkill -KILL -f "python -m acp.train"; tmux kill-session -t slab19P2b_train 2>/dev/null; sleep 20
  START_IT=$SW PLAIN=1 bash $P/launchP2b.sh >> $ST 2>&1; exit 4; }
while :; do
  it=$(tail -n 1 $N/metrics.jsonl 2>/dev/null | grep -o '"it": [0-9]*' | grep -o '[0-9]*')
  [ $(grep -c "" $N/metrics.jsonl) -ge $((n0 + 35)) ] && break        # 35 rows of THIS start
  [ -f $N/FAILED ] && [ $(( $(date +%s) - t0 )) -gt 120 ] && fallback "run FAILED: $(tail -n 2 $N/progress.log | tr '\n' ' ')"
  [ $(( $(date +%s) - t0 )) -gt 4500 ] && fallback "no iteration $((SW + 35)) after 75 min (last ${it:-none})"
  sleep 30
done
# the rows of the first (stopped) start are in metrics.jsonl too; the check reads the last rows
$PY $P/smoke_check_SA.py $N $SW 0,3,7 > $N/smoke_check_SA_r2.txt 2>&1 && { touch $P/SMOKE_P2B_OK; st "SMOKE OK (restart): $(grep -E 'last row' $N/smoke_check_SA_r2.txt | cut -c1-400)"; } \
  || fallback "$(tail -n 1 $N/smoke_check_SA_r2.txt)"
lt0=$(stat -c %Y $N/latest.pt)
until [ $(stat -c %Y $N/latest.pt) -gt $lt0 ]; do [ -f $N/FAILED ] && { st "P2b FAILED later: ALERT"; touch $P/ALERT_P2B; exit 5; }; sleep 60; done
sleep 30; $PY $P/smoke_check_SA.py $N $SW 0,3,7 > $N/smoke_check_SA_2.txt 2>&1 && st "second check OK (latest.pt rewritten): $(grep 'planner identical' $N/smoke_check_SA_2.txt)" \
  || { st "second check FAILED: $(tail -n 1 $N/smoke_check_SA_2.txt) (run left going; ALERT)"; touch $P/ALERT_P2B; }
st "smoke done"
