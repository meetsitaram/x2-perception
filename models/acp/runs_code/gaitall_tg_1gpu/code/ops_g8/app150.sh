#!/usr/bin/env bash
# 150-seed apparatus comparison of students with one pair (2026-11-30): seeds 2000-2149 in 30 chunks of 5 per student.
#   bash app150.sh <pair_dir> <out_dir> <student key>...   (keys as in score_g8.sh: y3 w3 y1)
set -u
D=$1; O=$2; shift 2; T=/mnt/filesystem-g4/tracks/acp; K=$T/evalkit; PY=/opt/acp_home/acp_env/bin/python
cd $K/repo
C="env MEMCAP_GB=64 PA_APPARATUS_DIR=/mnt/filesystem-g4/data/apparatus EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$K/assets/robot_description OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ACP_ARM_MODE=swing CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACPD_RENDER=ray ACP_HANDOVER_DIR=$D PA_TERRAIN_DIR=$K/assets/extended_v5"
declare -A STU
STU[y1]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_y1.pt"
STU[y3]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_y3_last.pt"
STU[w3]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=8,4 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_w3.pt"
for s in "$@"; do
  mkdir -p $O/app150_$s
  for k in $(seq 0 29); do
    ( $C ${STU[$s]} timeout 7200 $PY eval/harness.py --adapter acp_depth:ACPDepth --apparatus ours --trials 5 --seed0 $((2000 + 5 * k)) --out $O/app150_$s/c$k > $O/app150_$s/c$k.log 2>&1 ) &
  done
done
wait
for s in "$@"; do
  echo "$s $(cat $O/app150_$s/c*.log | grep -o 'final-station stop: headline [0-9]* / [0-9]*' | awk '{k+=$4; n+=$6} END {print k " / " n}')"
done > $O/app150.txt
touch $O/APP150_DONE
