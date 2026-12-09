#!/usr/bin/env bash
# record NIST training-route clips on CPU (ray-cast depth), teacher pair on true maps: inputs of the CPU tests T2 / T3 / T4
. /home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/nist_v4_app_20261206/tools/env.sh; cd $REPO
export MUJOCO_GL=disable ACPD_RENDER=ray ACPD_MODE=record ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 ACP_HANDOVER_DIR=/home/stickbot/acp_robot_candidates/slab19D_35000
for r in $@; do
  ACPD_OUT=$REPO/models/acp_depth/kit_S/clip/data APP_ROUTE=route_stu_$r.json nice -n 10 $PY eval/harness.py --adapter acp_depth:ACPDepth --apparatus ours_v4 --trials 1 --seed0 7990 --keep-traj all --out models/acp_depth/kit_S/clip/run_$r --label "student clip record $r" > models/acp_depth/kit_S/clip/run_$r.log 2>&1 &
done; wait; echo DONE > models/acp_depth/kit_S/clip/DONE
