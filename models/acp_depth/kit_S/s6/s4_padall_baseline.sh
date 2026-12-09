#!/usr/bin/env bash
# S4 + D 36,000 robot-mode padall NIST 50 on the desktop GPU (2026-12-08, S6 brief: gate vs S4): the eval monitor's queued
# run_robot_padall.sh second half (its unit was lost in the reboot; S5 half dropped). Same stu() from tools/run.sh, under the CPU lock.
set -uo pipefail
. /home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/nist_v4_app_20261206/tools/env.sh
cd $REPO; O=eval/out/nist_v4_app_20261206; W=$O
. $REPO/eval/out/watch_common.sh
source <(awk '/^merge\(\)/,/^}$/' $O/tools/run.sh; awk '/^stu\(\)/,/^}$/' $O/tools/run.sh)
st() { echo "$(date -u +%FT%TZ) $*" >> $O/STATUS_ROBOT_PADALL; }
cpu_lock "robot padall S4_D36000 (acp student S6 baseline)"; st "S4_D36000 lock held (S6 agent)"
CAM="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120"
t=S4_D36000; STU_ENV="$CAM ACPD_STUDENT=$HOME/acp_local/student_S/S4/student.pt ACP_HANDOVER_DIR=$HOME/acp_robot_candidates/slab19D_36000"
st "$t start"; systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 bash -c "$(declare -f stu merge); O=$O REPO=$REPO PY=$PY STU_ENV='$STU_ENV' stu $t student padall"
st "$t end: $(cat $O/${t}_padall/DONE $O/${t}_padall/FAILED 2>/dev/null)"
cpu_unlock
