#!/usr/bin/env bash
# Student-only apparatus failures (user 2026-12-05 ~9:30 pm PT "show me the ones that teacher succeeds but student fails"):
# standard recipe (render_vis.py: ACP overlay from the maps ACP was GIVEN, waist depth inset, dressed apparatus textures),
# last ~20 s before the failure. Plus the teacher (M_main 36,000, perfect maps) on c_a36's seed 2006 fixed, same section.
set -u
export REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
O=$REPO/eval/out/student_app_gap_20261205; A=$REPO/eval/out/student_Cd/app; PY="$HOME/Projects/gwbc-x2/.venv/bin/python"
P=$HOME/acp_robot_candidates/M_main_036000
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description ACP_TOOLS_DIR=$REPO/eval/out/ours_v2_build/frozen_tools \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACP_HOLD_LATCH=1 COURSE_SLOPE_GATE=strict \
       SOLID_COURSE_CACHE=$REPO/eval/out/ours_v2_build/solid_cache
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH APP_VARY APP_PAD
echo RUNNING > $O/STATUS
# 2. renders (EGL)
export PYTHONPATH=$HOME/.cache/x2-render-pydeps RENDER_MINIMAL=1 MUJOCO_GL=egl RENDER_CHASE_ELEV=-48 RENDER_CHASE_DIST=3.6
win() { "$PY" -c "
import numpy as np,sys; z=np.load('$1'); t=z['t']; w=z['wp']; wp=int(sys.argv[1])
if wp<0: e=float(t[-1]); print(max(0,e-20), e)
else:
    i=int(np.argmax(w>=wp)); e=float(t[i]); print(max(0,e-17), min(float(t[-1]), e+4))" $2; }
R() { local run=$1 seed=$2 ep=$3 out=$4 cap=$5 wp=$6; read S E < <(win $run/traj/$seed.npz $wp)
  ( ulimit -v 14000000; "$PY" models/acp_depth/render_vis.py $run $seed $out "$cap" --extra $ep --t0 $S --t1 $E ) >> $O/render.log 2>&1
  [ -f $out ] && ffmpeg -loglevel error -y -i $out -vf "fps=12/$(python3 -c "print($E-$S)"),scale=640:-1,tile=4x3" -frames:v 1 ${out%.mp4}_sheet.png
  echo "$out window $S-$E" >> $O/windows.txt; }
R $A/C_d_robot_fixed/part_2000 2000 $A/C_d_robot_fixed/maps_2000/ep0001.npz $O/C_d_fixed_2000_stairs.mp4 \
  "MuJoCo | student C_d (waist depth, D435 noise + delay) + ACP M_main 36,000 | ours_v3 fixed, seed 2000 | falls up the stairs (wp 29)" -1 &
R $A/C_d_robot_pad/part_2042 2042 $A/C_d_robot_pad/maps_2042/ep0001.npz $O/C_d_pad_2042_rampstart_turn.mp4 \
  "MuJoCo | student C_d (waist depth, D435 noise + delay) + ACP M_main 36,000 | ours_v3 pad, seed 2042 | falls at B2 ramp-start turn" -1 &
R $A/c_a36_robot_fixed/part_2000 2006 $A/c_a36_robot_fixed/maps_2000/ep0007.npz $O/c_a36_fixed_2006_rampstart_turn.mp4 \
  "MuJoCo | student c_a36 (waist depth, D435 noise + delay) + ACP M_main 36,000 | ours_v3 fixed, seed 2006 | falls at B2 ramp-start turn 3/3" -1 &
wait
# 1. teacher sim (CPU, under the shared eval CPU lock)
W=$O; . $REPO/eval/out/watch_common.sh
if [ ! -f $O/teacher_2006/run/results.json ]; then
  cpu_lock teacher2006
  ( env CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACP_HANDOVER_DIR=$P ACP_REC_DIR=$O/teacher_2006/rec timeout 1800 "$PY" \
      $REPO/eval/out/renders_M_main_035500_walks/tools/run_rec.py --adapter acprec:ACPRec --apparatus ours_v3 --trials 1 --seed0 2006 \
      --keep-traj all --out $O/teacher_2006/run --label "teacher M_main 36000 perfect maps (render)" > $O/teacher_2006.log 2>&1 )
  cpu_unlock
fi
if [ -f $O/teacher_2006/run/traj/2006.npz ]; then
  R $O/teacher_2006/run 2006 $O/teacher_2006/rec/ep0001.npz $O/teacher_fixed_2006_rampstart_turn.mp4 \
    "MuJoCo | teacher ACP M_main 36,000, PERFECT maps | ours_v3 fixed, seed 2006 | same B2 ramp-start turn (student c_a36 fell here)" 21
fi
echo DONE > $O/STATUS
