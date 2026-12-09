#!/usr/bin/env bash
# Controlled test (2026-11-30, user: "are there any numbers that can show the differences between solid and non solid 4x4s?"):
# the same 4x4 courses in the eval sim with the physics floor as solid boxes (PHYS_FLOOR=solid, the default) or as the height field
# (PHYS_FLOOR=heightfield; the eval raster is 2 cm, training's is 4 cm), true maps, 24 walks each, strikes from the eval's events.
#   bash solid_vs_hfield.sh <out dir> <name>=<pair dir> ...
set -u
O=$1; shift; K=/mnt/filesystem-g4/tracks/acp/evalkit; P=/opt/acp_home/acp_env/bin/python; mkdir -p $O; cd $K/repo
C="env MEMCAP_GB=64 PA_APPARATUS_DIR=/mnt/filesystem-g4/data/apparatus EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$K/assets/robot_description OMP_NUM_THREADS=1 ACP_ARM_MODE=swing CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable PA_TERRAIN_DIR=$K/assets/extended_v5 ACPD_MODE=truth"
for np in "$@"; do n=${np%%=*}; d=${np#*=}
  for fl in ${FLOORS:-solid heightfield}; do
    for t in acp_log_L1 acp_log_L2; do
      o=$O/${n}_${fl}_$t
      ( $C ACP_HANDOVER_DIR=$d PHYS_FLOOR=${fl%%_*} ${HFENV:-} timeout 5400 $P eval/ladder.py --adapter acp_depth:ACPDepth --step 20 --tests $t --trials 24 --out $o > $o.log 2>&1
        $C ACP_HANDOVER_DIR=$d PHYS_FLOOR=${fl%%_*} ${HFENV:-} ZE_STRIKES=events timeout 3600 $P models/acp/zone_eval.py $o --out $o.zone.json > $o.zone.log 2>&1 ) &
    done
  done
done
wait
touch $O/DONE
