#!/usr/bin/env bash
# Late-map check (2026-11-30, user: "we need to find out and confirm if late maps improve or not"): pairs with perfect maps
# delivered late (ACPD_DELAY_STEPS 0 / 3 / 5 / 8 = 0 / 60 / 100 / 160 ms) on acp_log_L1 (square 5 cm beam), acp_log_L2 (8.9 cm, 20 deg)
# 24 walks each and on the 72 4x4-family routes; and with fine_w3 in the loop at camera delay 0 / 80 / 120 ms on acp_log_L2.
#   bash delay_sweep.sh <out dir> <name>=<pair dir> ...      (at most 30 processes at once)
set -u
O=$1; shift; K=/mnt/filesystem-g4/tracks/acp/evalkit; P=/opt/acp_home/acp_env/bin/python; mkdir -p $O; cd $K/repo
C="env MEMCAP_GB=64 PA_APPARATUS_DIR=/mnt/filesystem-g4/data/apparatus EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$K/assets/robot_description OMP_NUM_THREADS=1 ACP_ARM_MODE=swing CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable PA_TERRAIN_DIR=$K/assets/extended_v5"
W3="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=8,4 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_w3.pt"
jobs=$O/jobs.txt; : > $jobs
for np in "$@"; do n=${np%%=*}; d=${np#*=}
  for dl in 0 3 5 8; do
    for t in acp_log_L1 acp_log_L2; do
      echo "$C ACP_HANDOVER_DIR=$d ACPD_MODE=truth ACPD_DELAY_STEPS=$dl timeout 5400 $P eval/ladder.py --adapter acp_depth:ACPDepth --step 20 --tests $t --trials 24 --out $O/${n}_d${dl}_$t > $O/${n}_d${dl}_$t.log 2>&1" >> $jobs
    done
    echo "$C ACP_HANDOVER_DIR=$d ACPD_MODE=truth ACPD_DELAY_STEPS=$dl ROUTE_ADAPTER=acp_depth:ACPDepth ACPD_OUT=$O/${n}_d${dl}_routes/data timeout 5400 $P models/acp_depth/route_eval.py --out $O/${n}_d${dl}_routes --levels 0-9 --per-type 18 --seeds 1 --workers 6 --seed 5 --plan models/acp_depth/routes_plan_4x4.json > $O/${n}_d${dl}_routes.log 2>&1; $C ZE_STRIKES=events timeout 3600 $P models/acp/zone_eval.py $O/${n}_d${dl}_routes/ladder --out $O/${n}_d${dl}_routes.zone.json > $O/${n}_d${dl}_routes.zone.log 2>&1" >> $jobs
  done
  for cd in 0 80 120; do
    echo "$C ACP_HANDOVER_DIR=$d $W3 ACPD_CAM_DELAY_MS=$cd timeout 5400 $P eval/ladder.py --adapter acp_depth:ACPDepth --step 20 --tests acp_log_L2 --trials 24 --out $O/${n}_w3cam${cd}_acp_log_L2 > $O/${n}_w3cam${cd}_acp_log_L2.log 2>&1" >> $jobs
  done
done
xargs -P 12 -I{} bash -c "{}" < $jobs
touch $O/DONE
