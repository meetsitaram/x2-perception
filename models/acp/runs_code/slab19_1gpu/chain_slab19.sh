#!/bin/bash
# slab19 chain on acp2 (2026-12-05; coordinator relaying the user's go, ~11:15 pm PT: "start work on slab19 branch and train it overnight").
# One GPU job at a time: wait until the GPU has no compute process and no acp.train runs (the sigma-0.10 test Q_s010 ends ~00:10 PT),
# then the 20-iteration GPU smoke -> smoke_check_slab19.py (finite metrics, slab/* logged, planner weights unchanged, realism gate
# passed, iteration time) -> the run (launch_slab19.sh ARM=run, with its export watcher). Any failed gate: no launch, FAILED <why>.
# Status: dev/slab19/chain.status (last line DONE / FAILED <why>). Usage: tmux new -d -s slab19_chain "HOME=$NODE_HOME bash chain_slab19.sh"
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19; R=$B/runs; ST=$D/chain.status; PY=$HOME/acp_env/bin/python
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
waitrun(){ while [ ! -f $1/DONE ] && [ ! -f $1/FAILED ]; do sleep 60; done; }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
say "chain start (waiting for a free GPU)"
while busy; do sleep 60; done
sleep 120; while busy; do sleep 60; done                        # the test's exporter may still start a CPU job; the GPU must stay free
say "GPU free"
if [ ! -f $D/SMOKE_OK ]; then
  ARM=smoke bash $D/launch_slab19.sh || { say "FAILED smoke launch (launch.log)"; exit 1; }
  waitrun $R/slab19_smoke_1gpu; tmux kill-session -t slab19smk_train 2>/dev/null
  [ -f $R/slab19_smoke_1gpu/DONE ] || { say "FAILED smoke run (runs/slab19_smoke_1gpu/progress.log, train.out)"; exit 1; }
  CUDA_VISIBLE_DEVICES= SMOKE_MAX_SWING_MISS=${SMOKE_MAX_SWING_MISS:-0.90} $PY $D/smoke_check_slab19.py $R/slab19_smoke_1gpu $D > /dev/null 2>&1
  [ -f $D/SMOKE_OK ] || { say "FAILED smoke check ($D/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E 'iter_s|planner' $D/smoke_summary.txt | tr '\n' ' ')"
  cp $R/slab19_smoke_1gpu/cfg/labels_*.pt $D/cfg/ 2>/dev/null; cp -p $R/slab19_smoke_1gpu/cfg/.*.solid_audit.*.json $D/cfg/ 2>/dev/null
fi
while busy; do sleep 60; done
ARM=run RUN_NAME=${RUN_NAME:-slab19_1gpu} bash $D/launch_slab19.sh || { say "FAILED run launch (launch.log)"; exit 1; }
RN=${RUN_NAME:-slab19_1gpu}; say "launched $RN ($R/$RN)"
waitrun $R/$RN
say "run ended: $(ls $R/$RN | grep -E '^(DONE|FAILED)$')"
say "DONE"
