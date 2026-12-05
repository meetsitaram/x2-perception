#!/usr/bin/env bash
# Scores one student under robot-like camera conditions (2026-11-29): the measured mount as the known centre with a narrow known
# spread, the hidden mount error ACPD_CAM_DR and the camera delay ACPD_CAM_DELAY_MS (eval/adapters/acp_depth.py). CPU only
# (ray-cast depth, the student on the CPU): may run beside a GPU job. Same seeds for every student.
#   bash models/acp_depth/score_delay_dr.sh <student dir> <waist|chest> [parts: a b c, default all]
# Output in <student dir>/dr/: (a) apparatus 50 seeds: clean_d0, noisy_d0, noisy_d60-120 (pair ACP_PAIR) and rel_noisy_d60-120
# (the pair on the robot, release/ckpt/acp); (b) the 4x4 log course acp_log_L2, 12 walks, D435 noise, delay 0 / 80 / 120 ms, both
# pairs: log_<pair>_d<ms>; (c) shadow_d<ms>: map error on walks driven by the true maps. Table: score_delay_dr_table.py.
set -uo pipefail
cd "$(dirname "$0")/../.."
S=$1; MOUNT=$2; PARTS=${3:-"a b c"}
PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"
ACP=${ACP_PAIR:-$HOME/acp_s3_v6f/pairs/034500}
REL=${ACP_RELEASE:-$HOME/projects/x2-perception/release/ckpt/acp}
case $MOUNT in waist) CP=-2.0; CR=0.0;; chest) CP=8.25; CR=-3.5;; *) echo "mount?"; exit 1;; esac
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       ACPD_CAM_MOUNT=$MOUNT ACPD_CAM_PITCH=$CP ACPD_CAM_ROLL=$CR ACPD_CAM_SPREAD=${CAM_SPREAD:-2,1} ACPD_CAM_DR=${CAM_DR:-1,1.5,1} \
       ACPD_STUDENT=$(pwd)/$S/student.pt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=$S/dr; mkdir -p $O
run() { systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 env "$@"; }
app() {   # tag pair noise delay
  for part in "2000 17" "2017 17" "2034 16"; do set -- $1 $2 $3 $4 $part
    [ -f $O/$1_$5/results.json ] && continue
    run ACP_HANDOVER_DIR=$2 ACPD_MODE=student ACPD_DEPTH_NOISE=$3 ACPD_CAM_DELAY_MS=$4 timeout 14400 "$PY_EVAL" eval/harness.py \
      --adapter acp_depth:ACPDepth --apparatus ours --trials $6 --seed0 $5 --out $O/$1_$5 > $O/$1_$5.log 2>&1 &
  done
}
lad() {   # tag pair mode delay
  [ -f $O/$1/train/acp_log_L2/results.json ] && return
  run ACP_HANDOVER_DIR=$2 ACPD_MODE=$3 ACPD_SHADOW=$(pwd)/$O/$1/maps ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=$4 timeout 7200 "$PY_EVAL" eval/ladder.py \
    --adapter acp_depth:ACPDepth --step 20 --tests acp_log_L2 --trials 12 --out $O/$1 > $O/$1.log 2>&1 &
}
for p in $PARTS; do case $p in
  a) app clean_d0 $ACP 0 0; app noisy_d0 $ACP 1 0; app noisy_d60-120 $ACP 1 60-120; app rel_noisy_d60-120 $REL 1 60-120;;
  b) for d in 0 80 120; do lad log_new_d$d $ACP student $d; lad log_rel_d$d $REL student $d; done;;
  c) for d in 0 80 120; do lad shadow_d$d $ACP shadow $d; done;;
esac; done
wait
echo "$(date +%F_%T) scored $S ($PARTS)" >> $O/DONE
