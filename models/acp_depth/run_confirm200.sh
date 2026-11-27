#!/usr/bin/env bash
# 200-seed paired confirmation (models/acp_depth/RECIPE.md "The bar"): perfect maps, chest fine_v3, pelvis fine_s3 and fine_s4,
# clean and D435-noisy depth (GPU depth render, ACPD_RENDER=gpu), our apparatus, fresh seeds 3000-3199. 3 processes per run (7 runs). Out: models/acp_depth/runs/c200/.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs; O=$R/c200; mkdir -p $O
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"
export MUJOCO_GL=egl ACPD_RENDER=gpu EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$HOME/projects/x2-perception/release/ckpt/acp ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description
run() {  # name mount mode noise student
  local nm=$1 mount=$2 mode=$3 noise=$4 st=$5
  for part in "3000 67" "3067 67" "3134 66"; do set -- $part
    [ -f $O/${nm}_$1/results.json ] && continue
    ( ulimit -v 12000000; ACPD_CAM_MOUNT=$mount ACPD_MODE=$mode ACPD_DEPTH_NOISE=$noise ACPD_STUDENT=$st timeout 21600 "$PY_EVAL" eval/harness.py \
      --adapter acp_depth:ACPDepth --apparatus ours --trials $2 --seed0 $1 --out $O/${nm}_$1 > $O/${nm}_$1.log 2>&1 ) &
  done
}
run perfect chest record 0 none
run chest_clean chest student 0 $(pwd)/$R/fine_v3/student.pt
run chest_noisy chest student 1 $(pwd)/$R/fine_v3/student.pt
run s3_clean pelvis student 0 $(pwd)/$R/fine_s3/student.pt
run s3_noisy pelvis student 1 $(pwd)/$R/fine_s3/student.pt
run s4_clean pelvis student 0 $(pwd)/$R/fine_s4/student.pt
run s4_noisy pelvis student 1 $(pwd)/$R/fine_s4/student.pt
wait
echo DONE
