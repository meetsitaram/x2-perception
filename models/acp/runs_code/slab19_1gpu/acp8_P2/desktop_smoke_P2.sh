#!/bin/bash
# slab19P2 smoke on the desktop RTX 5090 (code-path test; acp8 keeps training slab19D_8gpu). Realism gate with the P2 flags, then
# ITERS iterations from the start checkpoint with the P2 flags, planner trained (no --freeze-planner), ACP_DIST_DEBUG=1 (planner sum per
# iteration), ACP_P2_DUMP (one flushed recorder batch with bad + clean grades -> unit test of the label path) -> smoke_check_P2.py.
# Status: ~/acp_local/slab19P2/STATUS. Run detached:
#   systemd-run --user --unit=slab19P2-smoke -p MemoryMax=32G -p MemorySwapMax=0 -p Nice=5 --setenv=HOME=$HOME bash desktop_smoke_P2.sh
set -u
K=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); P=$K/acp8_P2
H=$HOME/acp_local/slab19P2; HD=$HOME/acp_local/slab19D; PY=$HOME/acp_local/env/bin/python; NE=${NE:-4000}; ITERS=${ITERS:-80}; ST=$H/STATUS
CK=${START_CKPT:-$HD/start/ckpt_034500.pt}; START=$((10#$(basename $CK .pt | sed 's/ckpt_//')))
CFG=$HD/data/goals/src_cfg_v3c_slab19D.json
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -q python && { say "FAILED: a python process on the 5090"; exit 1; }
N=$H/runs/smoke_P2; rm -rf $N; mkdir -p $N/probe $N/pool_archive
rsync -a --exclude __pycache__ $H/code/ $N/code/
ln -sfn $HOME/acp_local/code_test/gear_sonic/data $N/code/gear_sonic/data 2>/dev/null; ln -sfn $HOME/acp_local/tools/simcheck $N/code/tools/simcheck 2>/dev/null
cp $CK $N/latest.pt; cp $CK $N/ckpt_start.pt; echo $START > $N/START_IT
{ bash $K/desktop_D/flags_D.sh $K; echo; grep -v "^#" $K/flags_slab19E.env; echo; grep -v "^#" $P/flags_slab19P2.env; echo
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe ACP_ARM_DATA=$HOME/harvested-motions/data/release_extras ACP_P2_DUMP=$N/p2_dump.pt"; } > $N/flags_P2.env
say "smoke start: $CK (it $START), NE $NE, $ITERS its"
( set -a; . <(grep -v '^#' $N/flags_P2.env); set +a
  export ACP_TOOLS_DIR=$N/code/tools PYTHONPATH=$N/code SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true" ACP_DIST_DEBUG=1
  env | grep -E "^ACP_|^X2_" | sort > $N/flags_used.txt
  cd $N/code
  $PY -m acp.realism_gate --data $CFG --run $N >> $N/gate.log 2>&1 || { echo "realism gate refused" >> $N/gate.log; exit 3; }
  echo "realism gate ok" >> $N/gate.log
  $PY -m acp.train --data $CFG --run $N --envs $NE --iters $((START + ITERS)) --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 \
    --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
    --s3-warmup 500 --replay 500000 --rec-envs $((NE / 4)) --probe-envs $((NE * 90 / 12000)) --gate-signal probe --ramp-gate 0 --seed 0 \
    --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json >> $N/train.out 2>&1 ); rc=$?
[ $rc = 0 ] || { say "FAILED smoke (rc $rc; $N/train.out, gate.log)"; exit 1; }
$PY $P/smoke_check_P2.py $N $CK 0 > $H/smoke_check.out 2>&1 && say "SMOKE_P2 OK: $(tail -4 $H/smoke_check.out | tr '\n' ' ' | cut -c1-300)" || { say "FAILED smoke check ($H/smoke_check.out)"; exit 1; }
if [ -f $N/p2_dump.pt ]; then
  PYTHONPATH=$N/code $PY $P/test_p2_labels.py $N/p2_dump.pt > $H/test_labels.out 2>&1 && { touch $H/LABELS_OK; say "LABELS_OK: $(tail -2 $H/test_labels.out | tr '\n' ' ')"; } || say "FAILED label test ($H/test_labels.out)"
else
  say "no p2_dump.pt (no flushed walk with both grades): label test on the recorded episode not run"
fi
touch $H/SMOKE_DONE
