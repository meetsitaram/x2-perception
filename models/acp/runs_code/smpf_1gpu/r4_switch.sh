#!/bin/bash
# smpf r4 switch (2026-12-02, user yes): ACP_PQ3_REF_MARKS=1 + ACP_PQ3_CLOSE_W0=1 (BAND=1 kept), flags + code_r4 (POOL blocks only, both
# switches default off). Stops smpf_train by its train PID (never pkill -f), latest.pt = newest ckpt, code/ files from code_r4 (originals in
# bak_pre_r4/), flags_smpf.env -> flags_r4.env (r3 flags kept as flags_smpf_r3.env), restarts smpf_train + watchers. Usage: bash r4_switch.sh
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
tmux kill-session -t smpf_chain 2>/dev/null || true; [ "${CHAINED:-0}" = 1 ] || tmux kill-session -t smpf_chain4 2>/dev/null || true
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { echo "train PID $PID still alive"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
CK=$(ls $N/ckpt_*.pt | sort | tail -1)
mkdir -p $N/bak_pre_r4/acp
for f in pq3.py zones.py pool.py planner.py env.py smpf_test.py; do [ -f $N/bak_pre_r4/acp/$f ] || cp $N/code/acp/$f $N/bak_pre_r4/acp/; cp $N/code_r4/acp/$f $N/code/acp/$f; done
cp $N/code_r4/acp/ref_marks_test.py $N/code/acp/
[ -f $N/flags_smpf_r3.env ] || cp $N/flags_smpf.env $N/flags_smpf_r3.env
cp $N/flags_r4.env $N/flags_smpf.env
cp $CK $N/latest.pt; rm -f $N/FAILED $N/DONE
echo "$(date -u +%FT%TZ) r4 switch: ACP_PQ3_REF_MARKS=1 + ACP_PQ3_CLOSE_W0=1 (BAND=1 kept), code_r4 in code/, restart from $(basename $CK) (latest.pt copy); r3 flags in flags_smpf_r3.env" >> $N/progress.log
tmux new-session -d -s smpf_train "bash $N/run.sh"
tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
sleep 5; tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
tmux ls
