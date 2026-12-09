#!/usr/bin/env bash
# A1 action-parity diagnosis for three student + pair combos (2026-12-08). Desktop, systemd scope with a memory cap per run.
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K6=$REPO/models/acp_depth/kit_S/s6; O=$HOME/acp_local/student_S/a1dbg; mkdir -p $O
cd $REPO; . eval/out/nist_v4_app_20261206/tools/env.sh; cd $REPO
C=$HOME/acp_robot_candidates; S4=$C/pkg_S4_p36000/student.pt; S5=$HOME/acp_local/student_S/S5/student.pt
for spec in S4_R36750:$S4:$C/pkg_S4_p36750/pair S4_D36000:$S4:$C/pkg_S4_p36000/pair S5_D36000:$S5:$C/pkg_S4_p36000/pair; do
  IFS=: read t S P <<< "$spec"
  ( ACP_HANDOVER_DIR=$P ACPD_STUDENT=$S ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist A1DBG_OUT=$O/$t.json \
    timeout 1800 systemd-run --user --scope -q -p MemoryMax=8G nice -n 5 "$PY" $K6/a1_dbg2.py 20 > $O/$t.log 2>&1; echo "$t rc $?" >> $O/STATUS ) &
done; wait; echo ALL_DONE >> $O/STATUS
