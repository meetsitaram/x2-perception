#!/bin/bash
# acp8 uid 1001: stop slab19P2w_8gpu (the 36,250 start, still building route maps), launch slab19P2w2_8gpu from slab19P2b_8gpu ckpt_038750
# (planner + Adam; user "lets fix it right now and resume training": P2b 38,500 = 44/50 NIST fixed), flags_slab19P2w.env, END 40,500.
# Smoke smoke2P2w.sh; fallback = P2b's flags unchanged as slab19P2c_8gpu from the same checkpoint. Log: switch_slab19P2w2_8gpu.status.
set -u; cd /tmp
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2b; ST=$P/switch_slab19P2w2_8gpu.status; PB=$B/runs/slab19P2b_8gpu; PW=$B/runs/slab19P2w_8gpu
st(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
export SRC_RUN=slab19P2b_8gpu START_IT=38750 END=40500
[ -f $PB/ckpt_038750.pt ] || { st "no ckpt_038750: stop"; exit 1; }
RUN_NAME=slab19P2w2_8gpu FLAGS_FILE=$P/flags_slab19P2w.env FLAGS_RUN=slab19P2b_8gpu DRY=1 bash $P/launchP2w.sh >> $ST 2>&1 || { st "DRY refused: P2w left running"; exit 2; }
tmux kill-session -t slab19P2w_smoke 2>/dev/null
echo "$(date -u +%FT%TZ) stopped during start-up (route maps) for slab19P2w2_8gpu (restart from P2b ckpt_038750)" > $PW/STOPPED
pkill -TERM -f "torchrun.*nproc_per_node 8"; for i in $(seq 60); do ps -eo cmd | grep -qE "python -m [a]cp\.train" || break; sleep 5; done
ps -eo cmd | grep -qE "python -m [a]cp\.train" && { pkill -KILL -f "python -m acp.train"; sleep 10; }
tmux kill-session -t slab19P2w_train 2>/dev/null
for i in $(seq 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 5; done
st "slab19P2w_8gpu stopped, GPU apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
RUN_NAME=slab19P2w2_8gpu FLAGS_FILE=$P/flags_slab19P2w.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh >> $ST 2>&1 || {
  st "launch refused -> fallback slab19P2c_8gpu"; RUN_NAME=slab19P2c_8gpu FLAGS_FILE=$PB/flags_slab19P2b.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh >> $ST 2>&1; touch $P/ALERT_P2W; exit 3; }
FB="START_IT=38750 SRC_RUN=slab19P2b_8gpu END=40500 RUN_NAME=slab19P2c_8gpu FLAGS_FILE=$PB/flags_slab19P2b.env FLAGS_RUN=slab19P2b_8gpu bash $P/launchP2w.sh"
tmux new-session -d -c /tmp -s slab19P2w2_smoke "RUN=slab19P2w2_8gpu N0=0 FALLBACK='$FB' bash $P/smoke2P2w.sh"
st "launched; smoke watcher tmux slab19P2w2_smoke"
