#!/bin/bash
# slab19 arm C on the desktop RTX 5090 (user 2026-12-06, "Yes, both"): arm B's recipe (a toe / heel rule miss = cost only, no anchor, frozen
# planner with cleanup 0.8 / script 0.2, blunt toe, strike on risers, sigma 1.0, ceiling 0.15, the slab curriculum) from arm B's latest
# checkpoint, plus:
#   (1) the step-down terms on the slab families: ACP_DESC_FAMS = defaults + slab19, slab19_stairs (desc_land / desc_support / desc_nosing);
#   (2) top_support: ACP_SLAB_TOPSUP=1, ACP_SLAB_W_TOPSUP (default 100 / s at full cost; reward_table_C.py);
#   (3) B's bug fixed: the toe / heel gates count planned step-up / step-down swings only (ACP_SLAB_GATE_PLANNED=1, as A r2).
# Steps (one GPU job on the 5090): wait until the unit slab19B has exited (never touches it) -> gates PARITY_OK / PROBE_OK / reward table /
# realism gate (refuses on any) -> 20-iteration GPU smoke + smoke_check_C.py -> the run (START .. START + LEN) with pair exports every 500
# iterations (export_pair_desktop.sh, CPU, nice 19) into ~/acp_local/slab19C/eval/pair_slab19C_<it>/ (desktop scorer -> eval/out/slab19C).
# Detached via install_C.sh (systemd --user unit slab19C, MemoryMax 40G). Status: ~/acp_local/slab19C/STATUS (last line).
set -u
K=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
H=$HOME/acp_local/slab19C; B=$HOME/acp_local/slab19B; PY=$HOME/acp_local/env/bin/python; NE=${NE:-6000}; LEN=${LEN:-2000}
W_TS=${W_TS:-100}
CFG=$B/data/ft_s3_df_v5zb_app_rs_v3c_slab19.json; ST=$H/STATUS
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
busy(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -q "python"; }
mkdir -p $H/runs $H/eval
say "start (NE $NE, LEN $LEN, W_TS $W_TS); waiting for slab19B to exit"
# 0. wait for arm B (unit slab19B) to finish; never stop it
n=0; while systemctl --user is-active -q slab19B; do sleep 60; n=$((n + 1)); [ $n -gt 1440 ] && { say "FAILED: slab19B still active after 24 h"; exit 1; }; done
say "slab19B inactive ($(tail -1 $B/STATUS | cut -c1-80))"
# 1. gates
[ -f $H/parity/PARITY_OK ] || { say "FAILED gate: no parity/PARITY_OK"; exit 1; }
[ -f $H/stage/PROBE_OK ] || { say "FAILED gate: no stage/PROBE_OK"; exit 1; }
$PY $K/reward_table_C.py $W_TS > $H/reward_table_C.txt 2>&1 || { say "FAILED gate: reward table ($H/reward_table_C.txt)"; exit 1; }
CK=$(ls $B/runs/slab19B_1gpu/ckpt_[0-9]*.pt | sort | tail -1); START=$((10#$(basename $CK .pt | sed 's/ckpt_//')))
END=$((START + LEN))
say "start checkpoint $CK (iteration $START) -> END $END"
[ -f $H/ckpt_start_src.pt ] || cp $CK $H/ckpt_start_src.pt
flags(){ grep -v "^#" $K/../M_main_1gpu/flags_M_main_v3.env; grep -v "^#" $K/flags_slab19_block.env; echo "ACP_SLAB_GATE_FAIL=0"
  grep -v "^#" $K/desktop_C/flags_slab19C.env | sed "s/^ACP_SLAB_W_TOPSUP=.*/ACP_SLAB_W_TOPSUP=$W_TS/"
  echo "ACP_POOL_WALKLOG=$1/walks.jsonl ACP_POOL_PROBE_DIR=$1/probe ACP_ARM_DATA=$HOME/harvested-motions/data/release_extras"; }
run(){  # run(NAME, END) -> trains in $H/runs/NAME; rc
  local N=$H/runs/$1 E=$2
  mkdir -p $N/probe $N/pool_archive
  [ -d $N/code ] || { rsync -a --exclude __pycache__ $K/code/ $N/code/; ln -sfn $HOME/acp_local/code_test/gear_sonic/data $N/code/gear_sonic/data
    ln -sfn $HOME/acp_local/tools/simcheck $N/code/tools/simcheck
    (cd $N/code && find . -name '*.py' -not -path './gear_sonic/data/*' | sort | xargs sha256sum | sha256sum | cut -c1-16) > $N/CODE_TREE; }
  [ -f $N/latest.pt ] || { cp $H/ckpt_start_src.pt $N/latest.pt; cp $H/ckpt_start_src.pt $N/ckpt_start.pt; echo $START > $N/START_IT; }
  flags $N > $N/flags_C.env; echo $N/flags_C.env > $N/flags_file_used.txt
  ( set -a; . <(grep -v '^#' $N/flags_C.env); set +a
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
  busy && { say "FAILED: another GPU process on the 5090"; exit 1; }
  run slab19C_smoke $((START + 20)); rc=$?
  [ $rc = 0 ] || { say "FAILED smoke (rc $rc; runs/slab19C_smoke/train.out, gate.log)"; exit 1; }
  $PY $K/desktop_C/smoke_check_C.py $H/runs/slab19C_smoke $H > $H/smoke_check.out 2>&1
  [ -f $H/SMOKE_OK ] || { say "FAILED smoke check ($H/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E 'iter_s|planner hash|top_support logs|app_desc_land' $H/smoke_summary.txt | tr '\n' ' ' | cut -c1-400)"
fi
busy && { say "FAILED: another GPU process on the 5090 before the run"; exit 1; }
# 3. the run + exports every 500 iterations
say "launch slab19C_1gpu $START -> $END"
( while :; do
    for ck in $(ls $H/runs/slab19C_1gpu/ckpt_[0-9]*.pt 2>/dev/null); do
      it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 500)) = 0 ] && [ $it -gt $START ] || continue
      D=$H/eval/pair_slab19C_$(printf %06d $it); [ -f $D/DONE ] || [ -f $D/.fail ] && continue
      sleep 30; PAIR_OUT=$D ACP_CODE=$H/runs/slab19C_1gpu/code ACP_FLAGS_FILE=$H/runs/slab19C_1gpu/flags_C.env nice -n 19 \
        bash $K/desktop_B/export_pair_desktop.sh $H/runs/slab19C_1gpu $it >> $H/export.log 2>&1 && say "export $it ok" || { touch $D/.fail; say "export $it FAILED"; }
    done
    [ -f $H/runs/slab19C_1gpu/DONE ] || [ -f $H/runs/slab19C_1gpu/FAILED ] && break; sleep 120
  done ) &
run slab19C_1gpu $END; rc=$?
[ $rc = 0 ] && touch $H/runs/slab19C_1gpu/DONE || touch $H/runs/slab19C_1gpu/FAILED
say "run ended rc $rc"; wait; say "DONE"
