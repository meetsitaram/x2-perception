#!/usr/bin/env bash
# Pelvis student round 5 (from-scratch lineage; RECIPE.md) on terrain-park extended_v5 (user, 2026-11-26: "Start training on them"):
# DAgger on fine_s3 (the best pelvis student on 200 seeds: 182 / 181 of 200 clean / noisy; fine_s4 174 / 166) over the new tile types nosed_stairs, wedge_field, beam_pile (ACP with perfect maps crosses them) plus a
# v4k-type round (levels 0-9, extras + stairs), then fine_s5 (300 epochs; data from data_t2 on: data_p1 and data_s1d, the oldest, are left out to stay under the 20 GB loader cap) and the apparatus score.
# stepping_stones are left out: ACP itself crosses 3 / 24 there (it needs ACP training first, on the cloud node).
# Waits for run_confirm200.sh (one GPU job at a time). Log: models/acp_depth/runs/run_pelvis_r5.log
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"; PY_GPU="$HOME/miniconda3/envs/g1_train/bin/python"
export MUJOCO_GL=egl ACPD_RENDER=gpu EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$HOME/projects/x2-perception/release/ckpt/acp ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 \
       X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description ACPD_CAM_MOUNT=pelvis ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 \
       ACPD_CAM_SPREAD=8,4 PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5
log() { echo "$(date +%F_%T) $*"; }
fail() { log "FAILED: $*"; exit 1; }
collect() {   # out, seed, per_type, extra, env...
  local out=$1 seed=$2 per=$3 extra=$4; shift 4
  if grep -q "^DONE" $out.log 2>/dev/null; then log "data $out already there"; return; fi
  ( ulimit -v 60000000; env "$@" "$PY_EVAL" models/acp_depth/collect.py --out $out --per-type $per --levels 0-9 ${extra:+--extra $extra} --seed $seed --workers 8 > $out.log 2>&1 )
  grep -q "^DONE" $out.log || fail "collect $out: $(tail -2 $out.log | cut -c1-200)"
  log "data $out: $(grep '^DONE' $out.log)"
}
train() {     # out, init, epochs, data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student.pt ] && grep -q "^DONE" $out.train.log 2>/dev/null; then log "student $out already trained"; return; fi
  mkdir -p $out
  systemd-run --user --scope -q -p MemoryMax=28G "$PY_GPU" models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep --init $init \
    > $out.train.log 2>&1 || fail "train $out: $(tail -3 $out.train.log | cut -c1-200)"
  log "trained $out: $(tail -1 $out.train.log | cut -c1-200)"
}
score() {
  local S=$1
  for noise in 0 1; do for part in "2000 17" "2017 17" "2034 16"; do set -- $part
    tag=$([ $noise = 1 ] && echo noisy || echo clean)
    ( ulimit -v 12000000; ACPD_MODE=student ACPD_DEPTH_NOISE=$noise ACPD_STUDENT=$(pwd)/$S/student.pt timeout 14400 "$PY_EVAL" eval/harness.py \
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
log "start round 5 (pelvis, extended_v5)"
collect $R/data_r5n 9 40 "" ACPD_TYPES=nosed_stairs,wedge_field,beam_pile,real_stairs ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_s3/student.pt
collect $R/data_r5d 10 35 single_beams:35,beam_fields:35,log_corridors:25,stairs:70 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_s3/student.pt
train $R/fine_s5 $R/fine_s3/best_state.pt 300 $R/data_t2/data $R/data_s2d/data $R/data_r5n/data $R/data_r5d/data
score $R/fine_s5
log DONE
