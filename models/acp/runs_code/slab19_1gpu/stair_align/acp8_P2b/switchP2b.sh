#!/bin/bash
# slab19P2 -> slab19P2b switch on acp8 (tmux slab19P2b_switch, uid 1001, HOME=/opt/acp_home). Status: dev/slab19P2b/switch.status.
#  1. wait for HASH_SA_OK (forwarded from the desktop) and STAGE_OK in dev/slab19P2b (DISARM there = exit; HASH_SA_FAILED = exit, P2 untouched)
#  2. SW = the first 250-boundary whose checkpoint is not written yet; wait for runs/slab19P2_8gpu/ckpt_<SW>.pt (written by os.replace:
#     its existence = complete), then stop slab19P2_8gpu at once (no wait for its export: the acp2 watcher exports it from the file)
#  3. launchP2b.sh DRY then real from ckpt_<SW>; 4. smoke = the run's own first 30-40 iterations: smoke_check_SA.py; on failure (or no
#     progress in 75 min after the start, route-seen maps take ~24 min): stop P2b, launchP2b.sh PLAIN=1 (slab19P2c_8gpu, plain P2 from the
#     same checkpoint) + ALERT_P2B. 5. a second check when latest.pt is first rewritten (planner changed).
set -u
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2b; PR=$B/runs/slab19P2_8gpu; ST=$P/switch.status; PY=$HOME/acp_env/bin/python
st(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
st "switch armed"
until [ -f $P/HASH_SA_OK ] && [ -f $P/STAGE_OK ]; do
  [ -f $P/DISARM ] && { st "DISARM: exit"; exit 0; }; [ -f $P/HASH_SA_FAILED ] && { st "HASH_SA_FAILED: exit, P2 untouched"; exit 1; }; sleep 30; done
LAST=$(ls $PR/ckpt_0*.pt | sed 's/.*ckpt_0*//; s/.pt//' | sort -n | tail -1); SW=$(( (LAST / 250 + 1) * 250 ))
[ $SW -ge 39000 ] && { st "no boundary left before 39,000 (last $LAST): exit"; exit 1; }
st "markers ok; switch at $SW (last written $LAST)"
until [ -f $PR/ckpt_$(printf %06d $SW).pt ]; do [ -f $P/DISARM ] && { st "DISARM: exit"; exit 0; }; [ -f $PR/DONE ] || [ -f $PR/FAILED ] && { st "P2 ended before $SW: exit"; exit 1; }; sleep 10; done
st "ckpt_$SW written; stopping slab19P2_8gpu"
echo "$(date -u +%FT%TZ) stopped at $SW for slab19P2b_8gpu (switchP2b.sh; user-approved restart with stair alignment)" > $PR/STOPPED
echo "$(date -u +%FT%TZ) STOPPED after ckpt $SW for slab19P2b_8gpu (stair alignment)" >> $PR/progress.log
pkill -TERM -f "torchrun.*nproc_per_node 8" ; for i in $(seq 60); do ps -eo cmd | grep -qE "python -m [a]cp\.train" || break; sleep 5; done
ps -eo cmd | grep -qE "python -m [a]cp\.train" && { pkill -KILL -f "python -m acp.train"; sleep 10; }
tmux kill-session -t slab19P2_train 2>/dev/null
for i in $(seq 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 5; done
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { st "GPU still busy after stop: ALERT"; touch $P/ALERT_P2B; exit 2; }
st "P2 stopped, GPUs free"
START_IT=$SW DRY=1 bash $P/launchP2b.sh >> $ST 2>&1 || { st "DRY refused -> plain P2 fallback"; START_IT=$SW PLAIN=1 bash $P/launchP2b.sh >> $ST 2>&1; touch $P/ALERT_P2B; exit 3; }
START_IT=$SW bash $P/launchP2b.sh >> $ST 2>&1 || { st "launch refused -> plain P2 fallback"; START_IT=$SW PLAIN=1 bash $P/launchP2b.sh >> $ST 2>&1; touch $P/ALERT_P2B; exit 3; }
N=$B/runs/slab19P2b_8gpu; t0=$(date +%s)
fallback(){ st "SMOKE FAILED ($1) -> stop P2b, plain P2 (slab19P2c_8gpu) from $SW"; touch $P/ALERT_P2B
  pkill -TERM -f "torchrun.*nproc_per_node 8"; sleep 60; pkill -KILL -f "python -m acp.train"; tmux kill-session -t slab19P2b_train 2>/dev/null; sleep 20
  START_IT=$SW PLAIN=1 bash $P/launchP2b.sh >> $ST 2>&1; exit 4; }
while :; do
  it=$(tail -n 1 $N/metrics.jsonl 2>/dev/null | grep -o '"it": [0-9]*' | grep -o '[0-9]*')
  [ -n "$it" ] && [ "$it" -ge $((SW + 35)) ] && break
  [ -f $N/FAILED ] && fallback "run FAILED: $(tail -n 2 $N/progress.log | tr '\n' ' ')"
  grep -q Traceback $N/train.out $N/rank*.out 2>/dev/null && fallback "Traceback"
  [ $(( $(date +%s) - t0 )) -gt 4500 ] && fallback "no iteration $((SW + 35)) after 75 min (last ${it:-none})"
  sleep 30
done
$PY $P/smoke_check_SA.py $N $SW 0,3,7 > $N/smoke_check_SA.txt 2>&1 && { touch $P/SMOKE_P2B_OK; st "SMOKE OK: $(grep -E 'last row|PASS' $N/smoke_check_SA.txt | tr '\n' ' ' | cut -c1-500)"; } \
  || fallback "$(tail -n 1 $N/smoke_check_SA.txt)"
st "first iterations: $(grep -E 'last row' $N/smoke_check_SA.txt | cut -c1-300)"
lt0=$(stat -c %Y $N/latest.pt)
until [ $(stat -c %Y $N/latest.pt) -gt $lt0 ]; do [ -f $N/FAILED ] && { st "P2b FAILED later: ALERT"; touch $P/ALERT_P2B; exit 5; }; sleep 60; done
sleep 30; $PY $P/smoke_check_SA.py $N $SW 0,3,7 > $N/smoke_check_SA_2.txt 2>&1 && st "second check OK (latest.pt rewritten): $(grep 'planner identical' $N/smoke_check_SA_2.txt)" \
  || { st "second check FAILED: $(tail -n 1 $N/smoke_check_SA_2.txt) (run left going; ALERT)"; touch $P/ALERT_P2B; }
st "switch done"
