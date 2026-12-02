#!/usr/bin/env bash
# Score one exported pair for the 4x4 population (2026-11-30), on CPUs 64-95,160-191 only (inside acp-aux.slice), as uid 1001.
#   bash score_g8.sh <pair_dir> <out_dir> <label>
# Everything chunked into parallel processes (coordinator: one full scorecard in under 30 minutes), three phases of at most ~46
# processes each; a piece whose output is complete is skipped (re-running finishes an interrupted card):
#   A  apparatus "ours" 50 seeds: perfect maps (10 x 5 seeds) and each student in the loop (2 students x 17 x 3 seeds)
#   B  126 routes (4x4 families + stairs, fixed plan): perfect maps (14 workers), each student (16 workers), then zone geometry / grades
#   C  acp_log_L1-L3 true maps, acp_log_L2 with each student, strike-perturbed acp_log_L2 at 0 / 100 ms
# Students (STUDENTS, default "y3 w3"): fine_y3_last (as fine_y1: waist, pitch -2, spread 2,1, DR, delay 60-120 ms), fine_y1 (waist, pitch -2, spread 2,1, camera DR, camera delay 60-120 ms, as trained) and fine_w3 (the robot's current
# student: waist, pitch 0, spread 8,4), both with D435 noise. Writes <out>/scorecard.md.
set -u
D=$1; O=$2; LABEL=$3; T=/mnt/filesystem-g4/tracks/acp; K=$T/evalkit; PY=/opt/acp_home/acp_env/bin/python
mkdir -p $O; cd $K/repo
C="env MEMCAP_GB=64 PA_APPARATUS_DIR=/mnt/filesystem-g4/data/apparatus EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$K/assets/robot_description OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ACP_ARM_MODE=swing CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACPD_RENDER=ray ACP_HANDOVER_DIR=$D PA_TERRAIN_DIR=$K/assets/extended_v5"
declare -A STU
STU[y1]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_y1.pt"
STU[y3]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_y3_last.pt"
STU[w3]="ACPD_MODE=student ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_CAM_SPREAD=8,4 ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$K/students/fine_w3.pt"
PLAN=$K/repo/models/acp_depth/routes_plan_4x4_stairs.json
done_app() { [ $(ls $1/c*.log 2>/dev/null | wc -l) -gt 0 ] && ! grep -L "final-station stop" $1/c*.log 2>/dev/null | grep -q .; }
app() {   # name nchunks per [env...]
  local name=$1 n=$2 per=$3; shift 3; local d=$O/$name; mkdir -p $d
  done_app $d && return
  for k in $(seq 0 $((n - 1))); do
    local tr=$per; [ $(( (k + 1) * per )) -gt 50 ] && tr=$(( 50 - k * per ))      # 50 seeds in all (2000-2049)
    ( $C "$@" timeout 5400 $PY eval/harness.py --adapter ${ADP:-acp:ACPHandover} --apparatus ours --trials $tr --seed0 $((2000 + k * per)) --out $d/c$k > $d/c$k.log 2>&1 ) &
  done
}
# ---- A: apparatus
ADP=acp:ACPHandover app app_perfect 10 5
for s in ${STUDENTS:-y3 w3}; do ADP=acp_depth:ACPDepth app app_$s 17 3 ${STU[$s]}; done
wait
# ---- B: routes
route() {   # name workers [env...]
  local name=$1 w=$2; shift 2
  grep -q "^DONE" $O/routes_$name.log 2>/dev/null || $C "$@" timeout 5400 $PY models/acp_depth/route_eval.py --out $O/routes_$name --levels 0-9 --per-type 18 --seeds 1 --workers $w --seed 5 --plan $PLAN > $O/routes_$name.log 2>&1
  [ -s $O/zone_$name.json ] || $C timeout 3600 $PY models/acp/zone_eval.py $O/routes_$name/ladder --out $O/zone_$name.json > $O/zone_$name.log 2>&1
  rm -rf $O/routes_$name/data
}
( route perfect 14 ) &
for s in ${STUDENTS:-y3 w3}; do ( route $s 16 ${STU[$s]} ROUTE_ADAPTER=acp_depth:ACPDepth ACPD_OUT=$O/routes_$s/data ) & done
wait
# ---- C: log courses and the strike test
lad() {   # out test [env...]
  local o=$1 t=$2; shift 2
  grep -q "^$t " $O/$o.log 2>/dev/null || $C "$@" timeout 3600 $PY eval/ladder.py --adapter acp_depth:ACPDepth --step 20 --tests $t --trials 12 --out $O/$o > $O/$o.log 2>&1
}
for t in acp_log_L1 acp_log_L2 acp_log_L3; do ( lad truth_$t $t ACPD_MODE=truth ) & done
for s in ${STUDENTS:-y3 w3}; do ( lad student_${s}_acp_log_L2 acp_log_L2 ${STU[$s]} ) & done
for dl in 0 5; do
  ( lad strike_d$((dl * 20)) acp_log_L2 ACPD_MODE=truth ACPD_DELAY_STEPS=$dl STRIKE_PERT=600,300,0.08,0.44 STRIKE_PERT_CLS=4x4
    [ -s $O/strike_d$((dl * 20)).zone.json ] || $C timeout 3600 $PY models/acp/zone_eval.py $O/strike_d$((dl * 20)) --out $O/strike_d$((dl * 20)).zone.json > $O/strike_d$((dl * 20)).zone.log 2>&1 ) &
done
wait
$PY $K/repo/models/acp/card_g8.py $O "$LABEL" > $O/scorecard.md 2>&1
touch $O/SCORED
