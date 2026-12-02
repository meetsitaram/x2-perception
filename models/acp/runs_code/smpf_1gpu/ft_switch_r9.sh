#!/bin/bash
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
log(){ echo "$(date -u +%FT%TZ) r9: $*" >> $N/progress.log; }
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
CK=$(ls $N/ckpt_*.pt | sort | tail -1); cp $CK $N/latest.pt
cp $N/flags_smpf.env $N/flags_smpf_r6.env; cp $N/flags_r9_ft.env $N/flags_smpf.env; rm -f $N/DONE $N/FAILED; echo "$(basename $CK)" > $N/r9_start_ckpt.txt
log "switch: FT limits loosened (LR_MAX 1e-4, PLR0 1e-4, KL 0.02, ENT 0.006, CLIP default 0.2, STD_CAP off, ANCHOR_W 0) + ACP_PQ3_ALT=0, restart from $(basename $CK); r6 flags in flags_smpf_r6.env"
tmux new-session -d -s smpf_train "bash $N/run.sh"
sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
