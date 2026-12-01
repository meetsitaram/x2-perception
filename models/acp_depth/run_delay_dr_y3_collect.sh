#!/usr/bin/env bash
# Waist round 3 data (2026-11-29): DAgger with fine_y1 on the pair that is ON THE ROBOT (release/ckpt/acp), same camera
# conditions as run_delay_dr.sh (delay 60-120 ms, hidden mount error, measured mount). fine_y1 / fine_y2 fell more often than
# fine_w3 on the apparatus with that pair under delay (43 / 42 vs 48 of 50); their DAgger data came from s3_v6f 34,500 only.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs; PY_EVAL="$HOME/Projects/gwbc-x2/.venv/bin/python"
export EVAL_REGRESSION=0 ACP_HANDOVER_DIR=$HOME/projects/x2-perception/release/ckpt/acp ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 \
       ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$R/fine_y1/student.pt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$R/data_y3d
systemd-run --user --scope -q -p MemoryMax=48G -p MemorySwapMax=0 -p CPUQuota=2400% "$PY_EVAL" models/acp_depth/collect.py --out $out --per-type 35 --levels 0-7 --extra single_beams:35,beam_fields:35,log_corridors:25 --seed 34 --workers 12 > $out.log 2>&1
