#!/usr/bin/env bash
# 100 more apparatus seeds (2050-2149) on the robot's pair with D435 noise, camera delay 60-120 ms and the hidden mount error,
# for a firmer paired comparison of waist students: bash models/acp_depth/score_delay_dr_more.sh <student dir> [student file]
# Output <student dir>/dr/relx_<seed0>/results.json. CPU only.
set -uo pipefail
cd "$(dirname "$0")/../.."
S=$1; F=${2:-student.pt}; PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"
export EVAL_REGRESSION=0 ACP_HANDOVER_DIR=${ACP_RELEASE:-$HOME/projects/x2-perception/release/ckpt/acp} ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 \
       ACPD_MODE=student ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$S/$F OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=$S/dr; mkdir -p $O
for s0 in 2050 2067 2084 2101 2118 2135; do n=$([ $s0 = 2135 ] && echo 15 || echo 17)
  [ -f $O/relx_$s0/results.json ] && continue
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 14400 "$PY_EVAL" eval/harness.py --adapter acp_depth:ACPDepth --apparatus ours --trials $n --seed0 $s0 --out $O/relx_$s0 > $O/relx_$s0.log 2>&1 &
done
wait
echo "$(date +%F_%T) relx done" >> $O/DONE_relx
