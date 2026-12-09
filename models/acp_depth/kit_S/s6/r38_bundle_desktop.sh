#!/usr/bin/env bash
# Bundle student_S4_pair38000_20261208 (coordinator 09:00 PT: for the user's gamepad sim review). Light desktop work only (ssh poll, file copies).
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K6=$REPO/models/acp_depth/kit_S/s6; L=$HOME/acp_local/student_S
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key); SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15"
T=/mnt/filesystem-g4/tracks/acp; R=$T/students/student_S; TG=S4_R3_38000; NAME=student_S4_pair38000_20261208; PK=$HOME/acp_robot_candidates/pkg_$TG
st() { echo "$(date -u +%F_%T) $*" >> $L/status_r38_desktop.txt; }
st "waiting for package + A1 on node acp"
until $SSH $A "test -f $R/pkg_$TG/A1_DONE || test -f $R/$TG.PKG_FAILED" 2>/dev/null; do sleep 15; done
$SSH $A "test -f $R/pkg_$TG/A1_DONE" || { st "FAILED: package"; exit 1; }
mkdir -p $PK; rsync -a -e "$SSH" $A:$R/pkg_$TG/ $PK/; st "package + A1: $(grep -h 'PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-400)"
nice -n 19 bash $K6/build_bundle_R38.sh S4 $PK $NAME > $L/$TG.bundle.log 2>&1 || { st "bundle FAILED: $(tail -2 $L/$TG.bundle.log)"; exit 1; }
B=$HOME/acp_deploy_bundles/$NAME; rsync -a -e "$SSH" $B $A:$T/robot_bundles/
lm=$(cd $B && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum); rm5=$($SSH $A "cd $T/robot_bundles/$NAME && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum")
[ "$lm" = "$rm5" ] && st "BUNDLE READY $B (robot_bundles copy md5 match)" || st "BUNDLE READY $B; robot_bundles copy md5 MISMATCH"; touch $L/$TG.BUNDLE_DONE
