#!/bin/bash
# slab19WP chain on acp2 (2026-12-07; kit README "slab19WP"; coordinator brief "pivot foot", user idea + correction of 2026-12-07).
#  0. inputs: dev/slab19WP/new/{pivot.py, pivot_test.py, pivot_simsmoke.py, env.py} on top of dev/slab19W/code (its env.py md5 must be the
#     base the patch was made on: BASE_ENV_MD5) -> dev/slab19WP/code, CODE_TREE; flags_WP_all.env = slab19W's flags_W_all.env + flags_slab19WP.env
#  1. tests: acp.pivot_test (PIVOT_OK) + reward tables D / W / WP -> TESTS_OK; desktop gates HASH_OK (flags-off rollout hash = D's 963e3fbb),
#     PIVOT_SIMSMOKE_OK (CPU env with the WP flags), PROBE_P_OK (wedges_D/pivot_probe.py on D 36,000) are copied in by the desktop.
#  2. waits for slab19W_1gpu's ckpt_<STOP_AT> (default 36250) and its pair export (eval/pair_slab19W_1gpu_<it>/DONE, <= 40 min), then stops
#     slab19W (tmux slab19W_train, slab19W_export, slab19W_chain; marker runs/slab19W_1gpu/STOPPED_FOR_WP), waits for the GPU to be free.
#  3. START_INFO = that checkpoint; launch_slab19WP.sh ARM=run (END 38,000; tmux slab19WP_train / slab19WP_export).
#  4. in-run smoke: after >= 22 metric rows AND latest.pt rewritten by the run (planner check), smoke_check_WP.py -> PIVOT_SMOKE_OK.
#     On PIVOT_SMOKE_FAILED (or no rows within 75 min): stop slab19WP, launch the fallback = slab19W unchanged from the same checkpoint
#     (PIVOT=0 RUN_NAME=slab19Wb_1gpu), write ALERT_WP.
#  5. waits for the run's end (the desktop unit slab19WP-scorer reads pair_slab19WP_1gpu_* itself; no links).
# Usage (acp2): tmux new -d -s slab19WP_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19WP/chain_slab19WP.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; E=$B/dev/slab19WP; EW=$B/dev/slab19W; R=$B/runs; EV=$B/eval; PY=$HOME/acp_env/bin/python; ST=$E/chain.status
W=$R/slab19W_1gpu; STOP_AT=${STOP_AT:-36250}
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
stop_run(){ tmux kill-session -t ${1}_train 2>/dev/null; pkill -f "acp.train .*--run $R/${1}_1gpu " 2>/dev/null; n=0; while busy && [ $n -lt 60 ]; do sleep 10; n=$((n + 1)); done; }
say "chain start"
# 0. inputs
for f in new/pivot.py new/pivot_test.py new/pivot_simsmoke.py new/env.py BASE_ENV_MD5 flags_slab19WP.env reward_table_D.py reward_table_E.py \
  reward_table_W.py reward_table_WP.py smoke_check_W.py smoke_check_WP.py launch_slab19WP.sh; do [ -e $E/$f ] || { say "FAILED: no $E/$f"; exit 7; }; done
if [ ! -f $E/CODE_TREE ]; then
  [ "$(md5sum $EW/code/acp/env.py | cut -c1-32)" = "$(cat $E/BASE_ENV_MD5)" ] || { say "FAILED: dev/slab19W/code/acp/env.py is not the patch base"; exit 6; }
  rm -rf $E/code; cp -a $EW/code $E/code; find $E/code -name __pycache__ -prune -exec rm -rf {} +
  cp $E/new/pivot.py $E/new/pivot_test.py $E/new/pivot_simsmoke.py $E/new/env.py $E/code/acp/
  treeh $E/code > $E/CODE_TREE
fi
{ cat $EW/flags_W_all.env; echo; cat $E/flags_slab19WP.env; } > $E/flags_WP_all.env
say "inputs ok: code $(cat $E/CODE_TREE) (W $(cat $EW/CODE_TREE) + pivot)"
# 1. tests
if [ ! -f $E/TESTS_OK ]; then
  ( cd $E/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.pivot_test && cd $E && $PY $E/reward_table_WP.py $E/flags_WP_all.env ) > $E/tests.log 2>&1 \
    && grep -q PIVOT_OK $E/tests.log && grep -q WP_TABLE_OK $E/tests.log && touch $E/TESTS_OK || { say "FAILED: tests (tests.log)"; exit 1; }
  say "tests ok (PIVOT_OK, WP_TABLE_OK)"
fi
n=0; while [ ! -f $E/HASH_OK ] || [ ! -f $E/PIVOT_SIMSMOKE_OK ] || [ ! -f $E/PROBE_P_OK ]; do
  ls $E/*_FAIL 2>/dev/null | grep -q . && { say "FAILED: desktop gate $(ls $E/*_FAIL); slab19W left running"; exit 7; }
  sleep 60; n=$((n + 1)); [ $((n % 30)) = 0 ] && say "waiting for desktop gates ($n min)"; done
say "desktop gates present"
# 2. wait for W's checkpoint and pair
CK=$W/ckpt_$(printf %06d $STOP_AT).pt; P=$EV/pair_slab19W_1gpu_$(printf %06d $STOP_AT)
if [ ! -f $E/START_INFO ]; then
  while [ ! -f $CK ]; do [ -f $W/FAILED ] && { say "FAILED: slab19W failed before $STOP_AT"; exit 1; }; sleep 30; done
  sleep 60
  IT=$(CUDA_VISIBLE_DEVICES= nice -n 10 $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $CK 2>/dev/null)
  [ "$IT" = "$STOP_AT" ] || { say "FAILED: $CK iteration '$IT'"; exit 4; }
  say "slab19W ckpt $STOP_AT present; waiting for its pair (<= 40 min)"
  n=0; while [ ! -f $P/DONE ] && [ ! -f $P/.fail ] && [ $n -lt 80 ]; do sleep 30; n=$((n + 1)); done
  say "pair $STOP_AT: $( [ -f $P/DONE ] && echo DONE || echo 'not exported (export log)')"
  echo "START=$STOP_AT START_CKPT=$CK START_SHA16=$(sha256sum $CK | cut -c1-16)" > $E/START_INFO
  ( cd $E && DRY=1 ARM=run bash $E/launch_slab19WP.sh ) >> $E/chain.log 2>&1 || { say "FAILED: dry launch refused ($E/launch.log); slab19W left running"; rm -f $E/START_INFO; exit 7; }
  touch $W/STOPPED_FOR_WP; echo "$(date -u +%FT%TZ) stopped after ckpt $STOP_AT for slab19WP (dev/slab19WP)" >> $W/progress.log
  tmux kill-session -t slab19W_chain 2>/dev/null
  stop_run slab19W
  [ -f $P/DONE ] && tmux kill-session -t slab19W_export 2>/dev/null
  busy && { say "FAILED: GPU still busy after stopping slab19W"; exit 2; }
  say "slab19W stopped at $(date -u +%T) (ckpt $STOP_AT kept)"
fi
# 3. launch
if [ ! -e $R/slab19WP_1gpu ]; then
  ARM=run bash $E/launch_slab19WP.sh >> $E/chain.log 2>&1 || { say "FAILED: WP launch ($E/launch.log)"; exit 1; }
  say "launched slab19WP_1gpu from $STOP_AT to 38000"
fi
N=$R/slab19WP_1gpu
# 4. in-run smoke
if [ ! -f $E/PIVOT_SMOKE_OK ]; then
  t0=$(stat -c %Y $N/latest.pt); n=0
  while :; do
    rows=$(grep -c . $N/metrics.jsonl 2>/dev/null || echo 0)
    [ "$rows" -ge 22 ] && [ "$(stat -c %Y $N/latest.pt)" -gt "$t0" ] && break
    [ -f $N/FAILED ] && break
    n=$((n + 1)); [ $n -gt 150 ] && break; sleep 60    # 2.5 h: seen-map build ~30 min + 20 min to the first latest.pt rewrite
  done
  CUDA_VISIBLE_DEVICES= $PY $E/smoke_check_WP.py $N $E > /dev/null 2>&1
  if [ ! -f $E/PIVOT_SMOKE_OK ]; then
    say "PIVOT SMOKE FAILED ($E/pivot_smoke_summary.txt; rows $(grep -c . $N/metrics.jsonl 2>/dev/null)); stopping slab19WP, fallback slab19Wb_1gpu"
    echo "slab19WP in-run smoke failed $(date -u +%FT%TZ): $E/pivot_smoke_summary.txt; fallback slab19Wb_1gpu" > $E/ALERT_WP
    stop_run slab19WP; tmux kill-session -t slab19WP_export 2>/dev/null; touch $N/FAILED
    PIVOT=0 RUN_NAME=slab19Wb_1gpu ARM=run bash $E/launch_slab19WP.sh >> $E/chain.log 2>&1 && say "fallback slab19Wb_1gpu launched" || say "FAILED: fallback launch"
    exit 1
  fi
  say "pivot smoke ok: $(grep -E '^WP:|^checks' $E/pivot_smoke_summary.txt | cut -c1-400 | tr '\n' ' ')"
fi
# 5. (2026-12-07 15:58) no pair links: the coordinator's desktop unit slab19WP-scorer (loop_WP.sh) reads pair_slab19WP_1gpu_* directly;
#    linking them as pair_slab19W_1gpu_* would make slab19W-scorer score them a second time. Wait for the run's end.
while { [ ! -f $N/DONE ] && [ ! -f $N/FAILED ]; } || tmux has-session -t slab19WP_export 2>/dev/null; do sleep 300; done
say "run ended: $(ls $N | grep -E '^(DONE|FAILED)$')"; say "DONE"
