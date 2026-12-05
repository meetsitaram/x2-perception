#!/usr/bin/env bash
# textured render of ACP M_main 36,000 on a supported nosed tile (eval monitor 2026-12-05; copy of fail_review_36000/tools/fr.sh)
#   rr.sh TYPE TILE ROUTE SEED
set -u
TYPE=$1; TILE=$2; RT=$3; SEED=$4; NAME=${TILE}_r${RT}
export REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO; H=/home/stickbot/acp_robot_candidates/M_main_036000; PY="$HOME/Projects/gwbc-x2/.venv/bin/python"
TD=$REPO/eval/out/v3_stairs_20261205/terrain_eval
O=$REPO/eval/out/v3_stairs_20261205/renders/$NAME; d=$O/sim; T=$REPO/eval/out/renders_M_main_035500_walks/tools
mkdir -p $d; echo RUNNING > $O/STATUS
[ -n "${SKIP_SIM:-}" ] || ( export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description ACP_HANDOVER_DIR=$H CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACP_ARM_MODE=swing PA_TERRAIN_DIR=$TD ACP_REC_DIR=$d/rec ACP_TOOLS_DIR=$REPO/eval/out/ours_v2_build/frozen_tools SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools
  unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
  timeout 2400 "$PY" $T/run_rec.py ladder $TYPE $TILE $RT $SEED $d/run > $d/sim.log 2>&1 )
RD=$(find $d/run -maxdepth 3 -type d -name "tp_${TYPE}_${TILE}_r${RT}" | head -1)
"$PY" -c "import json;t=json.load(open('$RD/results.json'))[0];print('resim:',t['reason'],'| t',t['time'],'s | waypoints',t['waypoints'],'/',t['of'])" > $O/outcome.txt
source eval/out/ours_v2_build/env.sh
export PYTHONPATH=$HOME/.cache/x2-render-pydeps RENDER_MINIMAL=1 MUJOCO_GL=egl ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 RENDER_CHASE_ELEV=-48 RENDER_CHASE_DIST=3.6
export PA_TERRAIN_DIR=$TD SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools ACP_ARM_MODE=swing
f=$O/full_1.5x.mp4; touch $O/render_start
$PY $REPO/eval/out/v3_stairs_20261205/tools/rendtools/rend.py $RD $SEED $d/rec/ep0001.npz $f 1.5 "MuJoCo replay | ACP M_main 36,000, perfect maps | nosed_stairs eval copy $TILE route $RT (supports added 2026-12-05), seed $SEED | 1.5x | inset: waist depth cam" > $O/render.log 2>&1 || { echo FAILED render > $O/STATUS; exit 1; }
dd=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $f)
ffmpeg -loglevel error -y -i $f -vf "scale=960:-2" -c:v libx264 -crf 30 -preset veryfast -an $O/_small.mp4
ffmpeg -loglevel error -y -i $f -vf "fps=$(python3 -c "print(12/$dd)"),drawtext=text='video %{eif\:t\:d}s':x=20:y=h-60:fontsize=44:fontcolor=yellow:box=1:boxcolor=black@0.7,scale=640:-1,tile=4x3" -frames:v 1 $O/_sheet.png
echo DONE > $O/STATUS
