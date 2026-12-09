#!/usr/bin/env bash
# Bundle S4 student + pair slab19R_8gpu 36,750 (coordinator 2026-12-08 04:40 PT plan: S4 with the new pair, no retraining). Package on node
# acp (post_pkg_s6.sh: obs_check.npz from the pair's obs_full), A1 parity on ours_v4 (desktop), bundle, copy to robot_bundles (md5).
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K=$REPO/models/acp_depth/kit_S; L=$HOME/acp_local/student_S
NP=/mnt/filesystem-g4/tracks/acp/eval/pair_slab19R_8gpu_036750; R=/mnt/filesystem-g4/tracks/acp/students/student_S; KN=/mnt/filesystem-g4/tracks/acp/students/kit_S/s6
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key); SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15"
NAME=student_S4_pair36750_$(date +%Y%m%d); PK=$HOME/acp_robot_candidates/pkg_S4_p36750
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_s4r.txt; }
$SSH $A "bash $KN/post_pkg_s6.sh $R/pkgsrc_S4 $NP $R/pkg_S4_p36750 > $R/pkg_S4r.log 2>&1" ; $SSH $A "test -f $R/pkg_S4_p36750/PKG_DONE" || { st "package FAILED"; exit 1; }
mkdir -p $PK; rsync -a -e "$SSH" $A:$R/pkg_S4_p36750/ $PK/; st "package: $(grep -h 'PARITY\|PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-300)"
cmp -s $PK/student.pt $L/S4/student.pt && st "student.pt = S4/student.pt" || st "WARNING student.pt differs from S4/student.pt (pkgsrc_S4/student_last.pt)"
( cd $REPO && . eval/out/nist_v4_app_20261206/tools/env.sh && ACP_HANDOVER_DIR=$PK/pair ACPD_STUDENT=$PK/student.pt ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
  timeout 1800 nice -n 5 "$PY" $K/a1_parity_v4.py 20 ) > $PK/a1_parity_v4.txt 2>&1
st "A1 parity: $(grep -v Warning $PK/a1_parity_v4.txt | tail -2 | tr '\n' ' ' | cut -c1-250)"
echo "== deploy core parity (A1, ours_v4, desktop)" >> $PK/checks.txt; grep -v Warning $PK/a1_parity_v4.txt | tail -6 >> $PK/checks.txt
bash $K/s6/build_bundle_S6.sh S4 $PK $NAME > $L/S4r.bundle.log 2>&1 || { st "bundle FAILED: $(tail -2 $L/S4r.bundle.log)"; exit 1; }
B=$HOME/acp_deploy_bundles/$NAME; st "bundle built: $B"
rsync -a -e "$SSH" $B $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/ && lm=$(cd $B && find . -type f | sort | xargs md5sum | md5sum) && rm5=$($SSH $A "cd /mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME && find . -type f | sort | xargs md5sum | md5sum")
[ "$lm" = "${rm5:-x}" ] && st "BUNDLE COPIED (md5 match): robot_bundles/$NAME" || st "BUNDLE COPY md5 MISMATCH"
st DONE
