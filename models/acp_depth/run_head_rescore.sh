#!/usr/bin/env bash
# Rescore perfect maps, chest fine_v3 and pelvis fine_s3 (clean + noisy) on our apparatus, seeds 2000-2049, with the head-level
# disturbance per hit (eval/harness.py head_dv, head_dv_quiet; user, 2026-11-26). Out: models/acp_depth/runs/head/<run>_<seed0>.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs; O=$R/head; mkdir -p $O
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"
export EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$HOME/projects/x2-perception/release/ckpt/acp ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description
run() {  # name mount mode noise student
  local nm=$1 mount=$2 mode=$3 noise=$4 st=$5
  for part in "2000 17" "2017 17" "2034 16"; do set -- $part
    ( ulimit -v 12000000; ACPD_CAM_MOUNT=$mount ACPD_MODE=$mode ACPD_DEPTH_NOISE=$noise ACPD_STUDENT=$st timeout 14400 "$PY_EVAL" eval/harness.py \
      --adapter acp_depth:ACPDepth --apparatus ours --trials $2 --seed0 $1 --out $O/${nm}_$1 > $O/${nm}_$1.log 2>&1 ) &
  done
}
run perfect chest record 0 none
run chest_clean chest student 0 $(pwd)/$R/fine_v3/student.pt
run chest_noisy chest student 1 $(pwd)/$R/fine_v3/student.pt
run pelvis_clean pelvis student 0 $(pwd)/$R/fine_s3/student.pt
run pelvis_noisy pelvis student 1 $(pwd)/$R/fine_s3/student.pt
wait
echo DONE
