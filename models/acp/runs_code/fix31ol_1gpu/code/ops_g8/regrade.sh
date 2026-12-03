#!/usr/bin/env bash
# Re-grade stored eval walks with the eval's own contact events as strikes (zone_eval ZE_STRIKES=events), 2026-11-30.
#   bash regrade.sh <card dir>...
K=/mnt/filesystem-g4/tracks/acp/evalkit; P=/opt/acp_home/acp_env/bin/python
cd $K/repo
for d in "$@"; do
  for n in perfect y3 y1 w3; do
    [ -d $d/routes_$n/ladder ] || continue
    env MEMCAP_GB=64 PA_TERRAIN_DIR=$K/assets/extended_v5 PA_ROBOT_DIR=$K/assets/robot_description X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES= ZE_STRIKES=events $P models/acp/zone_eval.py $d/routes_$n/ladder --out $d/zone_${n}_ev.json > $d/zone_${n}_ev.log 2>&1 &
  done
done
wait
