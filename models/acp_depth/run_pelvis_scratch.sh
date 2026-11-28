#!/usr/bin/env bash
# Pelvis-camera fine-map student trained from scratch (user, 2026-11-26: no warm start from the chest student; targets are ACP's perfect terrain maps only).
#   data_p1  teacher data, ACP on perfect scans, camera on the pelvis (ACPD_CAM_MOUNT=pelvis; offsets +-4 deg pitch, +-2 deg roll)
#   fine_s1  trained on data_p1 from random weights (fine_p1 / fine_p2 in run_pelvis.sh were warm-started from the chest fine_v3: 39 / 42)
#   data_s1d DAgger: ACP walks on fine_s1's scans with D435 noise in the loop, the true scans recorded
#   fine_s2  trained on data_p1 + data_s1d, continuing fine_s1
#   score    fine_s2 on our apparatus, seeds 2000-2049, clean and with D435 noise (chest fine_v3: 41 / 46; perfect scans 46)
# Log: models/acp_depth/runs/run_pelvis_scratch.log, one line per stage, DONE or FAILED at the end.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"; PY_GPU="$HOME/miniconda3/envs/g1_train/bin/python"
ACP=$(cd ../../../release/ckpt/acp 2>/dev/null && pwd || echo "$HOME/projects/x2-perception/release/ckpt/acp")
export EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$ACP ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       ACPD_CAM_MOUNT=pelvis ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=8,4
log() { echo "$(date +%F_%T) $*"; }
fail() { log "FAILED: $*"; exit 1; }
collect() {   # out, extra env...
  local out=$1; shift
  if grep -q "^DONE" $out.log 2>/dev/null; then log "data $out already there"; return; fi
  ( ulimit -v 60000000; env "$@" "$PY_EVAL" models/acp_depth/collect.py --out $out --per-type 35 --workers 20 > $out.log 2>&1 )
  grep -q "^DONE" $out.log || fail "collect $out: $(tail -2 $out.log | cut -c1-200)"
  log "data $out: $(grep '^DONE' $out.log)"
}
train() {     # out, init, epochs, data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student.pt ] && grep -q "^DONE" $out.train.log 2>/dev/null; then log "student $out already trained"; return; fi
  mkdir -p $out
  systemd-run --user --scope -q -p MemoryMax=28G "$PY_GPU" models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep $([ "$init" = none ] || echo --init $init) \
    > $out.train.log 2>&1 || fail "train $out: $(tail -3 $out.train.log | cut -c1-200)"
  log "trained $out: $(tail -1 $out.train.log | cut -c1-200)"
}
score() {     # student_dir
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
log "start (camera: pelvis)"
collect $R/data_p1
train $R/fine_s1 none 150 $R/data_p1/data
collect $R/data_s1d ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_s1/student.pt
train $R/fine_s2 $R/fine_s1/best_state.pt 150 $R/data_p1/data $R/data_s1d/data
score $R/fine_s2
log DONE
