#!/usr/bin/env bash
# Desktop side of S4ft_R36750 (light: ssh polls, file copies; no simulation while the gamepad sim runs). Waits for the node's package + A1,
# builds bundle student_S4ft_pair36750_<date> (build_bundle_S6.sh), copies it to robot_bundles (md5), then waits for the gate and scores it
# against S4 + R 36,750 and the teacher (wedge_split.py). Status ~/acp_local/student_S/status_fb_desktop.txt.
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K6=$REPO/models/acp_depth/kit_S/s6; L=$HOME/acp_local/student_S
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key); SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15"
R=/mnt/filesystem-g4/tracks/acp/students/student_S; N=S4ft_R36750; NAME=student_S4ft_pair36750_$(date +%Y%m%d); PK=$HOME/acp_robot_candidates/pkg_$N
st() { echo "$(date -u +%F_%T) $*" >> $L/status_fb_desktop.txt; }
until $SSH $A "test -f $R/pkg_$N/A1_DONE || test -f $R/$N.FAILED" 2>/dev/null; do sleep 60; done
$SSH $A "test -f $R/$N.FAILED" && { st "node chain FAILED"; exit 1; }
mkdir -p $PK $L/$N; rsync -a -e "$SSH" $A:$R/pkg_$N/ $PK/; rsync -a -e "$SSH" $A:$R/$N/ $L/$N/
st "package + A1: $(grep -h 'PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-300)"
nice -n 15 bash $K6/build_bundle_S6.sh $N $PK $NAME > $L/$N.bundle.log 2>&1 || { st "bundle FAILED: $(tail -2 $L/$N.bundle.log)"; exit 1; }
B=$HOME/acp_deploy_bundles/$NAME; rsync -a -e "$SSH" $B $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/
lm=$(cd $B && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum); rm5=$($SSH $A "cd /mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum")
[ "$lm" = "$rm5" ] && st "BUNDLE $B copied (md5 match)" || st "BUNDLE $B copy md5 MISMATCH"; touch $L/$N.BUNDLE_DONE
until $SSH $A "test -f $R/$N.GATE_DONE" 2>/dev/null; do sleep 60; done
G=$L/$N/gate; mkdir -p $G; F="--include=*/ --include=results.json --include=DONE --include=FAILED --exclude=* --prune-empty-dirs"
for v in fixed vary padall; do rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/nist_v4_app_20261206/${N}_$v/ $G/FT_$v/; done
for v in fixed padall; do ln -sfn $REPO/eval/out/nist_v4_app_20261206/S4_R36750_$v $G/S4R_$v; done
rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/nist_v4_app_20261206/S4_R36750_vary_g3/ $G/vg3/
mkdir -p $G/S4R_vary/run; python3 -c "
import json,glob; R=[r for f in sorted(glob.glob('$REPO/eval/out/nist_v4_app_20261206/S4_R36750_vary_g2/part_*/results.json')+glob.glob('$G/vg3/part_*/results.json')) for r in json.load(open(f))]
json.dump(R,open('$G/S4R_vary/run/results.json','w')); print(len(R))"
for v in fixed vary padall; do rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/p2_nist150/R_36750_$v/ $G/T_$v/; done
python3 $K6/wedge_split.py $G FT S4R T > $G/gates.md 2>&1; cp $G/gates.md $B/reference/score_table.md
rsync -a -e "$SSH" $G/gates.md $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME/reference/score_table.md
st "GATE: $(tr '\n' ' ' < $G/gates.md | cut -c1-600)"; touch $L/$N.DONE
