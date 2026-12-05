#!/bin/bash
# smpf r3 switch (PREPARED, run only on the coordinator go): stop smpf_train by its train PID (never pkill -f), latest.pt = ckpt_032500,
# flags_smpf.env -> flags_band.env (backup flags_smpf_r2.env), restart smpf_train; archive and watchers kept. Usage: bash band_switch.sh
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; CK=$N/ckpt_032500.pt
[ -f $CK ] || { echo "no $CK yet"; exit 1; }
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { echo "train PID $PID still alive"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
cp $N/flags_smpf.env $N/flags_smpf_r2.env; cp $N/flags_band.env $N/flags_smpf.env
cp $CK $N/latest.pt; rm -f $N/FAILED $N/DONE
echo "$(date -u +%FT%TZ) r3 switch: ACP_PQ3_BAND=1 (flags only), restart from ckpt_032500 (latest.pt copy); r2 flags in flags_smpf_r2.env" >> $N/progress.log
tmux new-session -d -s smpf_train "bash $N/run.sh"
tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
tmux ls
