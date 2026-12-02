#!/bin/bash
# smpf r6 (2026-12-02, coordinator task 1): Part C with a bigger gap: ACP_PQ3_ALT_MIND=0.10 (alternative >= 10 cm from rank 1),
# ACP_PQ3_ALT_KC=16 (top-4 of a 5 cm grid holds almost no point >= 10 cm away; 16 keeps the alternative reachable), MAXD 0.25 kept.
# Flags only; restart from the newest ckpt; r5 flags kept as flags_smpf_r5.env.
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
log(){ echo "$(date -u +%FT%TZ) r6: $*" >> $N/progress.log; }
cp $N/flags_r5_alt.env $N/flags_r6_mind.env
printf "# smpf r6 (2026-12-02): Part C bigger gap\nACP_PQ3_ALT_MIND=0.10\nACP_PQ3_ALT_KC=16\n" >> $N/flags_r6_mind.env
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
CK=$(ls $N/ckpt_*.pt | sort | tail -1); cp $CK $N/latest.pt
cp $N/flags_smpf.env $N/flags_smpf_r5.env; cp $N/flags_r6_mind.env $N/flags_smpf.env; rm -f $N/DONE $N/FAILED
echo "$(basename $CK)" > $N/r6_start_ckpt.txt
log "switch: ACP_PQ3_ALT_MIND=0.10 ALT_KC=16 (flags only, Part C still on), restart from $(basename $CK); r5 flags in flags_smpf_r5.env"
tmux new-session -d -s smpf_train "bash $N/run.sh"
sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
