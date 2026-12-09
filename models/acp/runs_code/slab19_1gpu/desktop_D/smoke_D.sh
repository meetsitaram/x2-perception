#!/bin/bash
# slab19D smoke on the desktop RTX 5090 (one GPU job; acp2 keeps training slab19C meanwhile). Gates in order, any failure stops it:
# PARITY_OK, PROBE_OK, reward_table_D.py, the realism gate (in run), then 20 iterations from the start checkpoint with the D flags and
# smoke_check_D.py. Status: ~/acp_local/slab19D/STATUS (last line). Run detached:
#   systemd-run --user --unit=slab19D-smoke -p MemoryMax=40G -p MemorySwapMax=0 -p Nice=5 --setenv=HOME=$HOME bash smoke_D.sh
set -u
K=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
H=$HOME/acp_local/slab19D; PY=$HOME/acp_local/env/bin/python; NE=${NE:-6000}; ST=$H/STATUS
CK=${START_CKPT:-$H/start/ckpt_034500.pt}; START=$((10#$(basename $CK .pt | sed 's/ckpt_//')))
CFG=$H/data/goals/src_cfg_v3c_slab19D.json
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
[ -f $H/parity/PARITY_OK ] || { say "FAILED gate: no parity/PARITY_OK"; exit 1; }
[ -f $H/PROBE_OK ] || { say "FAILED gate: no PROBE_OK"; exit 1; }
$PY $K/reward_table_D.py $K/flags_slab19D.env > $H/reward_table_D.txt 2>&1 || { say "FAILED gate: reward table"; exit 1; }
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -q python && { say "FAILED: a python process on the 5090"; exit 1; }
N=$H/runs/slab19D_smoke; rm -rf $N; mkdir -p $N/probe $N/pool_archive
bash $HOME/acp_local/slab19D/sync_code.sh; rsync -a $H/code/ $N/code/
cp $CK $N/latest.pt; cp $CK $N/ckpt_start.pt; echo $START > $N/START_IT
{ bash $K/desktop_D/flags_D.sh $K; echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe ACP_ARM_DATA=$HOME/harvested-motions/data/release_extras"; } > $N/flags_D.env
say "smoke start: $CK (it $START), NE $NE"
( set -a; . <(grep -v '^#' $N/flags_D.env); set +a
  export ACP_TOOLS_DIR=$N/code/tools PYTHONPATH=$N/code SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
  env | grep -E "^ACP_|^X2_" | sort > $N/flags_used.txt
  cd $N/code
  $PY -m acp.realism_gate --data $CFG --run $N >> $N/gate.log 2>&1 || { echo "realism gate refused" >> $N/gate.log; exit 3; }
  $PY -m acp.train --data $CFG --run $N --envs $NE --iters $((START + 20)) --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 \
    --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
    --s3-warmup 500 --replay 500000 --rec-envs $((NE / 8)) --probe-envs $((NE * 90 / 12000)) --gate-signal probe --ramp-gate 0 --seed 0 \
    --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json --freeze-planner $N/ckpt_start.pt >> $N/train.out 2>&1 ); rc=$?
[ $rc = 0 ] || { say "FAILED smoke (rc $rc; $N/train.out, gate.log)"; exit 1; }
$PY $K/desktop_D/smoke_check_D.py $N $H > $H/smoke_check.out 2>&1
[ -f $H/SMOKE_OK ] || { say "FAILED smoke check ($H/smoke_summary.txt)"; exit 1; }
say "smoke OK: $(grep -E 'iter_s|planner hash' $H/smoke_summary.txt | tr '\n' ' ' | cut -c1-200)"
