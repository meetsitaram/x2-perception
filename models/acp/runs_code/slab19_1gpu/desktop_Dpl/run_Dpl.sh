#!/bin/bash
# slab19D_pl (2026-12-06, user "find out how our changes can help with the planner now not frozen"): arm D on the desktop RTX 5090 with the
# planner TRAINED: identical to acp2 slab19D_1gpu (same start C ckpt_034500 sha 75a244a9, same NIST r3 data cfg, same flags) except
# ACP_SLAB_FREEZE=0 and no --freeze-planner (planner updates as in the main runs: Adam lr 1e-4 Table S5, ten updates of 4,096 per
# iteration once the replay holds 1,000; no extra planner flag exists; ACP_SLAB_PLOSS only logs a frozen planner's loss).
# Steps: waits for the 5090 to be free (smoke3 done, SMOKE_OK) -> 10-iteration smoke + planner weight-sum change (must change) -> run to
# END with ckpt every 250 and pair exports every 250 (CPU, nice 19) into ~/acp_local/slab19Dpl/eval/pair_slab19Dpl_<it>/.
# Unit: systemd-run --user --unit=slab19Dpl -p MemoryMax=48G -p MemorySwapMax=0 -p Nice=5 --setenv=HOME=$HOME bash run_Dpl.sh
# Status: ~/acp_local/slab19Dpl/STATUS (last line).
set -u
K=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
DD=$HOME/acp_local/slab19D; H=$HOME/acp_local/slab19Dpl; PY=$HOME/acp_local/env/bin/python; NE=${NE:-6000}; END=${END:-37500}
CK=$DD/start/ckpt_034500.pt; START=34500; CFG=$DD/data/goals/src_cfg_v3c_slab19D.json; ST=$H/STATUS
mkdir -p $H/runs $H/eval
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; }
say "start (NE $NE, END $END)"
while systemctl --user is-active -q slab19D-smoke3; do sleep 15; done
[ -f $DD/SMOKE_OK ] || { say "FAILED gate: no D SMOKE_OK (desktop smoke on r3)"; exit 1; }
[ -f $DD/PROBE_OK ] && [ -f $DD/parity/PARITY_OK ] || { say "FAILED gate: D probe / parity"; exit 1; }
n=0; while busy && [ $n -lt 40 ]; do sleep 15; n=$((n + 1)); done; busy && { say "FAILED: 5090 busy"; exit 1; }
[ "$(sha256sum $CK | cut -c1-8)" = 75a244a9 ] || { say "FAILED: start ckpt sha"; exit 1; }
run(){  # run NAME ITERS
  local N=$H/runs/$1
  mkdir -p $N/probe $N/pool_archive
  [ -d $N/code ] || { rsync -a --exclude __pycache__ $DD/code/ $N/code/; }
  [ -f $N/latest.pt ] || { cp $CK $N/latest.pt; cp $CK $N/ckpt_start.pt; echo $START > $N/START_IT; }
  { bash $K/desktop_D/flags_D.sh $K; echo; echo "ACP_SLAB_FREEZE=0"
    echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe ACP_ARM_DATA=$HOME/harvested-motions/data/release_extras"; } > $N/flags_Dpl.env
  ( set -a; . <(grep -v '^#' $N/flags_Dpl.env); set +a
    export ACP_TOOLS_DIR=$N/code/tools PYTHONPATH=$N/code SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
    env | grep -E "^ACP_|^X2_" | sort > $N/flags_used.txt
    cd $N/code
    $PY -m acp.realism_gate --data $CFG --run $N >> $N/gate.log 2>&1 || { echo "realism gate refused" >> $N/gate.log; exit 3; }
    $PY -m acp.train --data $CFG --run $N --envs $NE --iters $2 --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 \
      --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
      --s3-warmup 500 --replay 500000 --rec-envs $((NE / 8)) --probe-envs $((NE * 90 / 12000)) --gate-signal probe --ramp-gate 0 --seed 0 \
      --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json >> $N/train.out 2>&1 )
}
wsum(){ $PY -c "
import torch,sys
a=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['planner'];b=torch.load(sys.argv[2],map_location='cpu',weights_only=False)['planner']
sa=sum(float(v.double().sum()) for v in a.values() if v.is_floating_point()); sb=sum(float(v.double().sum()) for v in b.values() if v.is_floating_point())
d=sum(float((a[k].double()-b[k].double()).abs().sum()) for k in a if a[k].is_floating_point())
n=sum(a[k].numel() for k in a if a[k].is_floating_point())
print(f'planner weight sum {sa:.6f} -> {sb:.6f} (change {sb-sa:+.6f}); mean |dw| {d/n:.3e} over {n} weights'); sys.exit(0 if d>0 else 1)" $1 $2; }
# 1. smoke: 10 iterations, the planner must change
if [ ! -f $H/SMOKE_OK ]; then
  rm -rf $H/runs/slab19Dpl_smoke; run slab19Dpl_smoke $((START + 10)); rc=$?
  [ $rc = 0 ] || { say "FAILED smoke (rc $rc; runs/slab19Dpl_smoke/train.out, gate.log)"; exit 1; }
  W=$(wsum $H/runs/slab19Dpl_smoke/ckpt_start.pt $H/runs/slab19Dpl_smoke/latest.pt); rc=$?
  say "smoke: $W; updates $(grep -o "updates[^,]*" $H/runs/slab19Dpl_smoke/train.out | tail -1)"
  [ $rc = 0 ] || { say "FAILED: planner weights unchanged after 10 iterations"; exit 1; }
  grep -iE "nan|Traceback" $H/runs/slab19Dpl_smoke/train.out | head -1 | grep -q . && { say "FAILED: smoke log has NaN / Traceback"; exit 1; }
  echo "$W" > $H/SMOKE_OK
fi
# 2. the run + exports every 250
say "launch slab19Dpl_1gpu -> $END"
R=$H/runs/slab19Dpl_1gpu
( while :; do
    for ck in $(ls $R/ckpt_[0-9]*.pt 2>/dev/null); do
      it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 250)) = 0 ] && [ $it -gt $START ] || continue
      P=$H/eval/pair_slab19Dpl_$(printf %06d $it); [ -f $P/DONE ] || [ -f $P/.fail ] && continue
      sleep 30; PAIR_OUT=$P ACP_CODE=$R/code ACP_FLAGS_FILE=$R/flags_Dpl.env nice -n 19 \
        bash $K/desktop_B/export_pair_desktop.sh $R $it >> $H/export.log 2>&1 && say "export $it ok" || { touch $P/.fail; say "export $it FAILED"; }
    done
    [ -f $R/DONE ] || [ -f $R/FAILED ] && break; sleep 120
  done ) &
run slab19Dpl_1gpu $END; rc=$?
[ $rc = 0 ] && touch $R/DONE || touch $R/FAILED
say "run ended rc $rc"; wait; say "DONE"
