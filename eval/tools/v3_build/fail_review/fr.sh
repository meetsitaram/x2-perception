#!/usr/bin/env bash
# Failure review of M_main 36,000 (user 2026-12-04 "review other failures one by one - get me renders"). Copy of
# renders_M_main_036000_timeout/job.sh, parametrised:  fr.sh ROUTE_NAME SEED EVAL_TIME "EVAL_REASON" EVAL_WP
set -u
NAME=$1; SEED=$2; TF=$3; shift 3; WP=${@: -1}; REASON="${*:1:$#-1}"   # xargs -I strips the quotes: rejoin the reason
TYPE=$(echo $NAME | sed -E 's/_L[0-9]+_v[0-9]+_r[0-9]+$//'); TILE=$(echo $NAME | sed -E 's/_r[0-9]+$//'); RT=$(echo $NAME | sed -E 's/.*_r([0-9]+)$/\1/')
export REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO; H=/home/stickbot/acp_robot_candidates/M_main_036000; PY="$HOME/Projects/gwbc-x2/.venv/bin/python"
O=$REPO/eval/out/fail_review_36000/$NAME; d=$O/sim; T=$REPO/eval/out/renders_M_main_035500_walks/tools
mkdir -p $d; echo RUNNING > $O/STATUS
[ -n "${SKIP_SIM:-}" ] || ( export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1    PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description ACP_HANDOVER_DIR=$H    CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACP_ARM_MODE=swing PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5    ACP_TOOLS_DIR=$REPO/eval/out/ours_v2_build/frozen_tools SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools ACP_REC_DIR=$d/rec
  unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
  timeout 2400 "$PY" $T/run_rec.py ladder $TYPE $TILE $RT $SEED $d/run > $d/sim.log 2>&1 )
RD=$(find $d/run -maxdepth 3 -type d -name "tp_${TYPE}_${TILE}_r${RT}" | head -1)
"$PY" - "$RD/results.json" "$TF" "$REASON" "$WP" > $O/outcome.txt <<'PYE'
import json,sys
t=json.load(open(sys.argv[1]))[0]
print(f"eval : {sys.argv[3]} | t {sys.argv[2]} s | waypoints {sys.argv[4]}")
print(f"resim: {t['reason']} | t {t['time']} s | waypoints {t['waypoints']}/{t['of']} | heading {t['stopped_heading_to']}")
print("REPRODUCED" if (t['reason']==sys.argv[3] and f"{t['waypoints']}/{t['of']}"==sys.argv[4]) else "DIFFERS")
print("reach_t", t.get('reach_t'))
PYE
source eval/out/ours_v2_build/env.sh
export PYTHONPATH=$HOME/.cache/x2-render-pydeps RENDER_MINIMAL=1 MUJOCO_GL=egl ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 RENDER_CHASE_ELEV=-48 RENDER_CHASE_DIST=3.6
export PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5 SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools ACP_ARM_MODE=swing
f=$O/full_1.5x.mp4
touch $O/render_start
$PY $T/rend.py $RD $SEED $d/rec/ep0001.npz $f 1.5 "MuJoCo replay | ACP M_main 36,000, perfect maps | extended_v5 $TILE route $RT, seed $SEED (route eval: $REASON) | 1.5x | inset: waist depth cam" > $O/render.log 2>&1 || { echo FAILED render > $O/STATUS; exit 1; }
dd=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $f)
# failure at video time ~ TF/1.5; keep last 20 s before it + 3 s after, whole video if shorter than 35 s
read S E < <(python3 -c "d=$dd;tf=$TF/1.5
print(*( (0,d) if d<35 else (max(0,tf-20),min(d,tf+3)) ))")
echo "video $dd s, fail at ~$(python3 -c "print(round($TF/1.5,1))") s, window $S-$E" >> $O/outcome.txt
ffmpeg -loglevel error -y -ss $S -to $E -i $f -vf "scale=960:-2" -c:v libx264 -crf 30 -preset veryfast -an $O/_small.mp4
ffmpeg -loglevel error -y -ss $S -to $E -i $f -vf "fps=$(python3 -c "print(12/($E-$S))"),drawtext=text='video %{eif\:t+$S\:d}s':x=20:y=h-60:fontsize=44:fontcolor=yellow:box=1:boxcolor=black@0.7,scale=640:-1,tile=4x3" -frames:v 1 $O/_sheet.png
echo DONE > $O/STATUS
