#!/usr/bin/env bash
# Waist-cam student, round 4 (hourly check rule, 2026-11-27): fine_w3 scored clean 40 / 50, noisy 46 / 50 against the bar of the
# pelvis fine_s3 (45 / 43): below on clean, so one more DAgger round in the same recipe:
#   data_w3d  DAgger: ACP walks on fine_w3's maps with D435 noise, the true maps recorded
#   fine_w4   all five sets (w1, w1d, w2t, w2d, w3d), continuing fine_w3; scored (50 seeds, clean and noisy); route check by run_waist_routes.sh
# Log: models/acp_depth/runs/run_waist_more.log
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"; PY_GPU="$HOME/miniconda3/envs/g1_train/bin/python"
ACP=$(cd ../../../release/ckpt/acp 2>/dev/null && pwd || echo "$HOME/projects/x2-perception/release/ckpt/acp")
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
log "start round 4 (camera: waist ring, 65 deg down)"
collect $R/data_w3d 15 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_w3/student.pt
train $R/fine_w4 $R/fine_w3/best_state.pt 300 $R/data_w1/data $R/data_w1d/data $R/data_w2t/data $R/data_w2d/data $R/data_w3d/data
score $R/fine_w4
log DONE
