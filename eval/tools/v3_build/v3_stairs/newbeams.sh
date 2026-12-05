#!/bin/bash
# nosed supports re-score at M_main 36,000 (old vs rail vs wall copies). Marker: NEWBEAMS.DONE / NEWBEAMS.FAILED
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO || exit 1
O=eval/out/v3_stairs_20261205; rm -f $O/NEWBEAMS.DONE $O/NEWBEAMS.FAILED
PY="$HOME/Projects/gwbc-x2/.venv/bin/python"
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description
unset SIM_REALISM_OVERRIDE STRIKE_PERT
export ACP_TOOLS_DIR=$REPO/eval/out/ours_v2_build/frozen_tools SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools
export ACP_HANDOVER_DIR=$HOME/acp_robot_candidates/M_main_036000
env CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACP_ARM_MODE=swing PA_TERRAIN_DIR=$REPO/$O/terrain_eval timeout 10800 nice -n 10 "$PY" $O/tools/probe_tagged.py \
   --out $O/newroutes_beams_036000 --levels 0-9 --per-type 18 --seeds 1 --workers 8 --seed 5 --plan $O/newroutes_beams_plan.json > $O/logs/newroutes_beams_036000.log 2>&1 \
  && touch $O/NEWBEAMS.DONE || touch $O/NEWBEAMS.FAILED
