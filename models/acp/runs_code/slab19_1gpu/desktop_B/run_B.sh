#!/bin/bash
# slab19 arm B on the desktop RTX 5090 (2026-12-05; user: "make use of local 5090 as well as the nebius node"). Identical to the acp2 run
# slab19_1gpu except ACP_SLAB_GATE_FAIL=0: a toe / heel rule miss is a cost only, the episode goes on (does ending the episode teach it to
# stall at the step?). Env count scaled to the 5090 (NE, default 6000; the main run 12000; rec / probe envs scaled alike).
# Steps (one GPU job on the 5090 at a time): fetch the node's object-audit caches for the slab goal tiles -> 20-iteration GPU smoke
# (gates as the main run: smoke_check_slab19.py) -> the run to END with pair exports every 500 iterations (export_pair_desktop.sh,
# CPU, nice 19) into ~/acp_local/slab19B/eval/pair_slab19B_<it>/ (the desktop scorer scores them as arm B, eval/out/slab19B).
# Run detached with install_B.sh (systemd --user unit slab19B, MemoryMax 40G). Status: ~/acp_local/slab19B/STATUS (last line).
set -u
K=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); REPO=$(cd $K/../../../.. && pwd)
H=$HOME/acp_local/slab19B; PY=$HOME/acp_local/env/bin/python; NE=${NE:-6000}; END=${END:-35000}; START=32500
CFG=$H/data/ft_s3_df_v5zb_app_rs_v3c_slab19.json; ST=$H/STATUS
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
busy(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -q "acp_local/env/bin/python"; }
mkdir -p $H/runs $H/eval
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
SSH="ssh ${KEY:+-i $KEY} -o BatchMode=yes -o ConnectTimeout=15"
say "start (NE $NE, END $END)"
# 1. the object-audit caches of the slab goal tiles (computed by the acp2 smoke's realism gate; content-keyed, so valid here)
for i in $(seq 1 120); do
  rsync -a -e "$SSH" "$A:/mnt/filesystem-g4/tracks/acp/data/goals/goal_tiles_v5zb_app_rs_v3c_slab19.json.*" $H/data/goals/ 2>/dev/null
  ls $H/data/goals/goal_tiles_v5zb_app_rs_v3c_slab19.json.objaudit_s3_* >/dev/null 2>&1 && break
  [ $i = 1 ] && say "waiting for the node's object audit of the slab tiles"; sleep 60
done
ls $H/data/goals/goal_tiles_v5zb_app_rs_v3c_slab19.json.objaudit_s3_* >/dev/null 2>&1 || { say "FAILED: no object audit from acp2 after 2 h"; exit 1; }
flags(){ grep -v "^#" $K/../M_main_1gpu/flags_M_main_v3.env; grep -v "^#" $K/flags_slab19_block.env; echo "ACP_SLAB_GATE_FAIL=0"
  echo "ACP_POOL_WALKLOG=$1/walks.jsonl ACP_POOL_PROBE_DIR=$1/probe ACP_ARM_DATA=$HOME/harvested-motions/data/release_extras"; }
run(){  # run(NAME, END) -> trains in $H/runs/NAME; rc
  local N=$H/runs/$1 E=$2
  mkdir -p $N/probe $N/pool_archive
  [ -d $N/code ] || { rsync -a --exclude __pycache__ $K/code/ $N/code/; ln -sfn $HOME/acp_local/code_test/gear_sonic/data $N/code/gear_sonic/data
    ln -sfn $HOME/acp_local/tools/simcheck $N/code/tools/simcheck; }
  [ -f $N/latest.pt ] || { cp $H/ckpt_032500.pt $N/latest.pt; cp $H/ckpt_032500.pt $N/ckpt_start.pt; echo $START > $N/START_IT; }
  flags $N > $N/flags_B.env; echo $N/flags_B.env > $N/flags_file_used.txt
  ( set -a; . <(grep -v '^#' $N/flags_B.env); set +a
    export ACP_TOOLS_DIR=$N/code/tools PYTHONPATH=$N/code SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
    env | grep -E "^ACP_|^X2_" | sort > $N/flags_used.txt
    cd $N/code
    $PY -m acp.realism_gate --data $CFG --run $N >> $N/gate.log 2>&1 || { echo "realism gate refused" >> $N/gate.log; exit 3; }
    $PY -m acp.train --data $CFG --run $N --envs $NE --iters $E --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 \
      --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
      --s3-warmup 500 --replay 500000 --rec-envs $((NE / 8)) --probe-envs $((NE * 90 / 12000)) --gate-signal probe --ramp-gate 0 --seed 0 \
      --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json --freeze-planner $N/ckpt_start.pt >> $N/train.out 2>&1 )
}
# 2. smoke (20 its) + gates
if [ ! -f $H/SMOKE_OK ]; then
  busy && { say "FAILED: another training process on the 5090"; exit 1; }
  run slab19B_smoke $((START + 20)); rc=$?
  [ $rc = 0 ] || { say "FAILED smoke (rc $rc; runs/slab19B_smoke/train.out, gate.log)"; exit 1; }
  $PY $K/smoke_check_slab19.py $H/runs/slab19B_smoke $H > /dev/null 2>&1
  [ -f $H/SMOKE_OK ] || { say "FAILED smoke check ($H/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E 'iter_s|planner hash' $H/smoke_summary.txt | tr '\n' ' ')"
fi
# 3. the run + exports every 500 iterations
say "launch slab19B_1gpu -> $END"
( while :; do
    for ck in $(ls $H/runs/slab19B_1gpu/ckpt_[0-9]*.pt 2>/dev/null); do
      it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 500)) = 0 ] && [ $it -gt $START ] || continue
      D=$H/eval/pair_slab19B_$(printf %06d $it); [ -f $D/DONE ] || [ -f $D/.fail ] && continue
      sleep 30; PAIR_OUT=$D ACP_CODE=$H/runs/slab19B_1gpu/code ACP_FLAGS_FILE=$H/runs/slab19B_1gpu/flags_B.env nice -n 19 \
        bash $K/desktop_B/export_pair_desktop.sh $H/runs/slab19B_1gpu $it >> $H/export.log 2>&1 && say "export $it ok" || { touch $D/.fail; say "export $it FAILED"; }
    done
    [ -f $H/runs/slab19B_1gpu/DONE ] || [ -f $H/runs/slab19B_1gpu/FAILED ] && break; sleep 120
  done ) &
run slab19B_1gpu $END; rc=$?
[ $rc = 0 ] && touch $H/runs/slab19B_1gpu/DONE || touch $H/runs/slab19B_1gpu/FAILED
say "run ended rc $rc"; wait; say "DONE"
