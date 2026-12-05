#!/usr/bin/env bash
# Waist-cam student on the FINE-TUNED ACP (user, 2026-11-28: "it is time to train the waist cam student at this point so we can
# test on real robot"; the rule from 2026-11-27: the student's next DAgger is on the fine-tuned ACP). Runs on the desktop RTX 5090
# (the Nebius node keeps training the teacher; one GPU job per node). Teacher pair (user, 2026-11-28: "get the latest acp
# checkpoint"): fork s3_v6f 33,500 (apparatus 48 / 50, routes 274 / 306 on perfect maps), a copy in ~/acp_teacher; data_x1 was
# collected with s3_v6 31,000 before the switch (kept: depth and true maps do not depend on the teacher). Override: ACP_PAIR=<pair dir>. Same camera and recipe as run_waist.sh / run_waist_more.sh:
#   data_x1   teacher data: the new ACP on perfect maps, waist-cam depth recorded
#   data_x1d  DAgger: the new ACP walks on fine_w4's maps with D435 noise, the true maps recorded
#   fine_x1   the five old sets + the two new ones, continuing fine_w4; scored on the apparatus with the new ACP (50 seeds, clean, noisy)
#   data_x2d  DAgger with fine_x1;  fine_x2 on all eight, continuing fine_x1; scored
# Bar: the new ACP on perfect maps (48 / 50). Routes: run_waist_routes.sh pattern, by hand for fine_x*. Log: runs/run_waist_v6.log
#   systemd-run --user --unit acpd-waist-v6 --collect -p WorkingDirectory=<repo> bash models/acp_depth/run_waist_v6.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"; PY_GPU="$HOME/miniconda3/envs/g1_train/bin/python"
ACP=${ACP_PAIR:-$HOME/acp_teacher/s3_v6f_033500}   # the fine-tuned ACP pair the student is trained for (planner + tracker export)
[ -f $ACP/planner_attn.onnx ] || { echo "no ACP pair at $ACP"; exit 1; }
export EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$ACP ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=8,4 \
       OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # each worker ran 32 math threads and fought the CPU cap (2026-11-27)
log() { echo "$(date +%F_%T) $*"; }
fail() { log "FAILED: $*"; exit 1; }
collect() {   # out, seed, extra env...
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then log "data $out already there"; return; fi
  systemd-run --user --scope -q -p MemoryMax=36G -p MemorySwapMax=0 -p CPUQuota=1200% env "$@" "$PY_EVAL" models/acp_depth/collect.py --out $out --per-type 35 --levels 0-7 --extra single_beams:35,beam_fields:35,log_corridors:25 --seed $seed --workers 10 > $out.log 2>&1
  grep -q "^DONE" $out.log || fail "collect $out: $(tail -2 $out.log | cut -c1-200)"
  log "data $out: $(grep '^DONE' $out.log)"
}
train() {     # out, init, epochs, data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student.pt ] && grep -q "^DONE" $out.train.log 2>/dev/null; then log "student $out already trained"; return; fi
  mkdir -p $out
  systemd-run --user --scope -q -p MemoryMax=28G -p MemorySwapMax=0 "$PY_GPU" models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep $([ "$init" = none ] || echo --init $init) \
    > $out.train.log 2>&1 || fail "train $out: $(tail -3 $out.train.log | cut -c1-200)"
  log "trained $out: $(tail -1 $out.train.log | cut -c1-200)"
}
score() {     # student_dir
  local S=$1
  for noise in 0 1; do for part in "2000 17" "2017 17" "2034 16"; do set -- $part
    tag=$([ $noise = 1 ] && echo noisy || echo clean)
    ( systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 env ACPD_MODE=student ACPD_DEPTH_NOISE=$noise ACPD_STUDENT=$(pwd)/$S/student.pt timeout 14400 "$PY_EVAL" eval/harness.py \
      --adapter acp_depth:ACPDepth --apparatus ours --trials $2 --seed0 $1 --out $S/${tag}_$1 > $S/${tag}_$1.log 2>&1 ) &
  done; done
  wait
  for tag in clean noisy; do
    log "$("$PY_EVAL" -c "
import json, glob
r = [t for f in sorted(glob.glob('$S/${tag}_*/results.json')) for t in json.load(open(f))]
print('$(basename $S) $tag: %d / %d' % (sum(bool(t['success']) for t in r), len(r)))")"
  done
}
log "start: waist-cam student on the fine-tuned ACP ($ACP)"
OLD="$R/data_w2t/data $R/data_w2d/data $R/data_w3d/data"   # the two oldest sets (w1, w1d) left out: seven sets are over the loader's 20 GB memory limit (2026-11-28); five fit, six in round 2 are checked when reached
collect $R/data_x1 21
collect $R/data_x1d 22 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_w4/student.pt
train $R/fine_x1 $R/fine_w4/best_state.pt 300 $OLD $R/data_x1/data $R/data_x1d/data
score $R/fine_x1
collect $R/data_x2d 23 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_x1/student.pt
train $R/fine_x2 $R/fine_x1/best_state.pt 300 $OLD $R/data_x1/data $R/data_x1d/data $R/data_x2d/data
score $R/fine_x2
log DONE
