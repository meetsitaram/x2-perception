#!/usr/bin/env bash
# Waist-cam fine-map student from scratch (user, 2026-11-27: camera on the waist ring between its two slots, 65 deg down:
# "Given ssr is at 50, let's change ours to 65 and restart the run"; 75 was started first and dropped). The pelvis-front students (fine_s1..s4) do not carry over: another place, tilt and link
# (the waist ring turns with the waist yaw joint). Same recipe as the pelvis lineage that met the bar (RECIPE.md), with the
# chest recipe's terrain from the first round (levels 0-7, extra 4x4 routes):
#   data_w1   teacher data: ACP on perfect maps, the waist cam's depth recorded (offsets +-4 deg pitch, +-2 deg roll)
#   fine_w1   from random weights on data_w1
#   data_w1d  DAgger: ACP walks on fine_w1's maps with D435 noise, the true maps recorded
#   fine_w2   data_w1 + data_w1d, continuing fine_w1; scored (50 seeds, clean and noisy)
#   data_w2t, data_w2d   a second teacher set and DAgger round; fine_w3 on all four; scored
# Bar: chest fine_v3 41 / 46 and pelvis fine_s3 45 / 43 of 50 (perfect maps 46). One GPU job at a time; every stage runs in its
# own memory-capped cgroup (the desktop crashed without, 2026-11-26). Log: models/acp_depth/runs/run_waist.log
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
log "start (camera: waist ring, 65 deg down)"
collect $R/data_w1 11
train $R/fine_w1 none 150 $R/data_w1/data
collect $R/data_w1d 12 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_w1/student.pt
train $R/fine_w2 $R/fine_w1/best_state.pt 300 $R/data_w1/data $R/data_w1d/data
score $R/fine_w2
collect $R/data_w2t 13
collect $R/data_w2d 14 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_w2/student.pt
train $R/fine_w3 $R/fine_w2/best_state.pt 300 $R/data_w1/data $R/data_w1d/data $R/data_w2t/data $R/data_w2d/data
score $R/fine_w3
log DONE
