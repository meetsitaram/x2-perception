#!/bin/bash
# smpf r4 switch (2026-12-02, user yes): ACP_PQ3_REF_MARKS=1 + ACP_PQ3_CLOSE_W0=1 (BAND=1 kept), flags only; code/ already patched in place by patch_smpf3.py (POOL blocks only, both
# switches default off). Stops smpf_train by its train PID (never pkill -f), latest.pt = newest ckpt,
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
tmux kill-session -t smpf_chain 2>/dev/null || true; [ "${CHAINED:-0}" = 1 ] || tmux kill-session -t smpf_chain4 2>/dev/null || true
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { echo "train PID $PID still alive"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
CK=$(ls $N/ckpt_*.pt | sort | tail -1)
[ -f $N/flags_smpf_r3.env ] || cp $N/flags_smpf.env $N/flags_smpf_r3.env
cp $N/flags_r4.env $N/flags_smpf.env
cp $CK $N/latest.pt; rm -f $N/FAILED $N/DONE
echo "$(date -u +%FT%TZ) r4 switch: ACP_PQ3_REF_MARKS=1 + ACP_PQ3_CLOSE_W0=1 (BAND=1 kept), restart from $(basename $CK) (latest.pt copy); r3 flags in flags_smpf_r3.env" >> $N/progress.log
tmux new-session -d -s smpf_train "bash $N/run.sh"
tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
sleep 5; tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
tmux ls
