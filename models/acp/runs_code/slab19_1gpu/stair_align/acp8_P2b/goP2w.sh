#!/bin/bash
# acp8 uid 1001: stop slab19P2b_8gpu now, launch slab19P2w_8gpu from slab19P2_8gpu ckpt_036250 (user 2026-12-07 "start right now from whatever
# best checkpoint we have": best measured pair 36,250, NIST r3 111/150) with flags_slab19P2w.env, END 38,500; smoke via smoke2P2w.sh,
# fallback = P2b's flags unchanged as slab19P2c_8gpu from the same checkpoint. Log: dev/slab19P2b/switch_slab19P2w_8gpu.status.
set -u; cd /tmp
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2b; ST=$P/switch_slab19P2w_8gpu.status; PB=$B/runs/slab19P2b_8gpu
st(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
export SRC_RUN=slab19P2_8gpu START_IT=36250 END=38500
CK=$B/runs/slab19P2_8gpu/ckpt_036250.pt; [ -f $CK ] || { st "no $CK: stop"; exit 1; }
START_IT=36250 RUN_NAME=slab19P2w_8gpu FLAGS_FILE=$P/flags_slab19P2w.env FLAGS_RUN=slab19P2b_8gpu DRY=1 bash $P/launchP2w.sh >> $ST 2>&1 || { st "DRY refused: P2b left running"; exit 2; }
LAST=$(tail -n 1 $PB/metrics.jsonl | grep -o '"it": [0-9]*' | grep -o '[0-9]*')
st "stopping slab19P2b_8gpu at it $LAST (last ckpt $(ls $PB/ckpt_0*.pt | tail -1 | xargs basename))"
echo "$(date -u +%FT%TZ) stopped at it $LAST for slab19P2w_8gpu (user: fair share back, start now from ckpt 36,250)" > $PB/STOPPED
tmux kill-session -t slab19P2b_smoke 2>/dev/null
pkill -TERM -f "torchrun.*nproc_per_node 8"; for i in $(seq 60); do ps -eo cmd | grep -qE "python -m [a]cp\.train" || break; sleep 5; done
ps -eo cmd | grep -qE "python -m [a]cp\.train" && { pkill -KILL -f "python -m acp.train"; sleep 10; }
tmux kill-session -t slab19P2b_train 2>/dev/null
for i in $(seq 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 5; done
st "P2b stopped, GPUs $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) apps"
START_IT=36250 RUN_NAME=slab19P2w_8gpu FLAGS_FILE=$P/flags_slab19P2w.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh >> $ST 2>&1 || {
  st "launch refused -> fallback slab19P2c_8gpu"; START_IT=36250 RUN_NAME=slab19P2c_8gpu FLAGS_FILE=$PB/flags_slab19P2b.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh >> $ST 2>&1; touch $P/ALERT_P2W; exit 3; }
FB="START_IT=36250 SRC_RUN=slab19P2_8gpu END=38500 RUN_NAME=slab19P2c_8gpu FLAGS_FILE=$PB/flags_slab19P2b.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh"
tmux new-session -d -c /tmp -s slab19P2w_smoke "RUN=slab19P2w_8gpu N0=0 FALLBACK='$FB' bash $P/smoke2P2w.sh"
st "launched; smoke watcher tmux slab19P2w_smoke"
