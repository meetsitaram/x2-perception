#!/bin/bash
# slab19C chain on acp2 (2026-12-06, coordinator ~05:00 PT: run slab19C on acp2 now) = chain_slab19.sh with dev/slab19C, smoke_check_C.py.
# One GPU job at a time: wait until the GPU has no compute process and no acp.train runs (the sigma-0.10 test Q_s010 ends ~00:10 PT),
# then the 20-iteration GPU smoke -> smoke_check_slab19.py (finite metrics, slab/* logged, planner weights unchanged, realism gate
# passed, iteration time) -> the run (launch_slab19.sh ARM=run, with its export watcher). Any failed gate: no launch, FAILED <why>.
# Status: dev/slab19/chain.status (last line DONE / FAILED <why>). Usage: tmux new -d -s slab19_chain "HOME=$NODE_HOME bash chain_slab19.sh"
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19C; R=$B/runs; ST=$D/chain.status; PY=$HOME/acp_env/bin/python
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
waitrun(){ while [ ! -f $1/DONE ] && [ ! -f $1/FAILED ]; do sleep 60; done; }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
# arm A's exporter (tmux slab19_export, coordinator: do not kill) converts pair 33,000 and may use the GPU briefly; its watcher never
# exits (the stopped run has no DONE / FAILED), so wait for that pair's DONE / .fail instead of the session
apair(){ P=$B/eval/pair_slab19_1gpu_r2_033000; [ ! -f $P/DONE ] && [ ! -f $P/.fail ]; }
say "chain start (waiting for a free GPU and arm A's pair 33,000)"
while busy || apair; do sleep 60; done
sleep 120; while busy; do sleep 60; done                        # the test's exporter may still start a CPU job; the GPU must stay free
say "GPU free"
if [ ! -f $D/SMOKE_OK ]; then
  ARM=smoke bash $D/launch_slab19C.sh || { say "FAILED smoke launch (launch.log)"; exit 1; }
  waitrun $R/slab19C_smoke_1gpu; tmux kill-session -t slab19Csmk_train 2>/dev/null
  [ -f $R/slab19C_smoke_1gpu/DONE ] || { say "FAILED smoke run (runs/slab19C_smoke_1gpu/progress.log, train.out)"; exit 1; }
  CUDA_VISIBLE_DEVICES= SMOKE_MAX_SWING_MISS=${SMOKE_MAX_SWING_MISS:-0.90} $PY $D/smoke_check_C.py $R/slab19C_smoke_1gpu $D > /dev/null 2>&1
  [ -f $D/SMOKE_OK ] || { say "FAILED smoke check ($D/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E 'iter_s|planner' $D/smoke_summary.txt | tr '\n' ' ')"
  cp $R/slab19C_smoke_1gpu/cfg/labels_*.pt $D/cfg/ 2>/dev/null; cp -p $R/slab19_smoke_1gpu/cfg/.*.solid_audit.*.json $D/cfg/ 2>/dev/null
fi
while busy || apair; do sleep 60; done
ARM=run RUN_NAME=${RUN_NAME:-slab19C_1gpu} bash $D/launch_slab19C.sh || { say "FAILED run launch (launch.log)"; exit 1; }
RN=${RUN_NAME:-slab19C_1gpu}; say "launched $RN ($R/$RN)"
waitrun $R/$RN
say "run ended: $(ls $R/$RN | grep -E '^(DONE|FAILED)$')"
say "DONE"
