#!/usr/bin/env bash
# Sim reference for the real-depth study (2026-12-08): S4 + R3 38,000 on ours_v4 seed 2000 fixed, one trial each:
# student (robot mode, D435 noise, delay) and record (true maps), with ACPD_EXTRA map/target dumps. Desktop, systemd scope, nice 10.
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; O=$HOME/acp_local/student_S/realdepth; mkdir -p $O
cd $REPO; . eval/out/nist_v4_app_20261206/tools/env.sh; cd $REPO
B=$HOME/acp_deploy_bundles/student_S4_pair38000_20261208; P=$HOME/acp_robot_candidates/pkg_S4_R3_38000/pair; S=$HOME/acp_robot_candidates/pkg_S4_R3_38000/student.pt
CAM="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120"
for m in student record; do
  mkdir -p $O/sim_$m/extra
  env $CAM ACPD_STUDENT=$S ACP_HANDOVER_DIR=$P ACPD_MODE=$m ACPD_EXTRA=$O/sim_$m/extra timeout 1800 nice -n 10 "$PY" eval/harness.py --adapter acp_depth:ACPDepth \
    --apparatus ours_v4 --trials 1 --seed0 2000 --keep-traj all --out $O/sim_$m/run > $O/sim_$m.log 2>&1 &
done; wait; echo DONE > $O/SIM_DONE
