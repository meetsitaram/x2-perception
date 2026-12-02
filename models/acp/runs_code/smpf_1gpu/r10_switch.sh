#!/bin/bash
# smpf r10 switch (2026-12-02): stop the r9 watcher and r9 train (by PID), restart from the newest checkpoint (latest.pt or ckpt_*, by mtime)
# with flags_r10.env (= flags_r9_ft.env + entropy 0.003 + std ceiling at the start weights). r9 flags kept in flags_smpf_r9.env.
set -eu
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
log(){ echo "$(date -u +%FT%TZ) r10: $*" >> $N/progress.log; }
tmux kill-session -t smpf_r9w 2>/dev/null && log "r9 watcher (smpf_r9w) stopped: r10 replaces it" || true
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null || true
CK=$(ls -t $N/latest.pt $N/ckpt_*.pt | head -1); cp $CK $N/r10_start.pt; cp $N/r10_start.pt $N/latest.pt
cp $N/flags_smpf.env $N/flags_smpf_r9.env; cp $N/flags_r10.env $N/flags_smpf.env; rm -f $N/DONE $N/FAILED
echo "$(basename $CK) $(date -u +%FT%TZ)" > $N/r10_start_ckpt.txt; touch $N/.r10_t0; echo $(( $(wc -l < $N/train.out) + 1 )) > $N/.r10_line0
log "switch: ACP_FT_ENT 0.006 -> 0.003, ACP_FT_STD_CAP=1 with ACP_FT_ANCHOR_CKPT unset (ceiling = start weights' std), anchor W 0; restart from $(basename $CK) (copied to r10_start.pt); r9 flags in flags_smpf_r9.env"
tmux new-session -d -s smpf_train "bash $N/run.sh"
sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
tmux has-session -t smpf_r10w 2>/dev/null || tmux new-session -d -s smpf_r10w "bash $N/r10_watch.sh"
