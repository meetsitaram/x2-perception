#!/usr/bin/env bash
# Desktop side of S5 (2026-12-07): wait for node acp's S5/TRAINED, pull S5, gate (kit_S/gate_S.sh, S4's protocol) with pair
# slab19P2b_8gpu 38,500, package on node acp (post_pkg_acp.sh), A1 parity on ours_v4 (desktop), bundle, copy to robot_bundles,
# then the step-down / step-up student checks (stepdown.py, as for S4). Status: ~/acp_local/student_S/status_r5P.txt; DONE / FAILED there.
#   systemd-run --user --unit stu-r5P --collect -p MemoryMax=2G bash run_r5p.sh
set -uo pipefail
IT=38500; REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K=$REPO/models/acp_depth/kit_S
L=$HOME/acp_local/student_S; P=$HOME/acp_robot_candidates/slab19P2b_038500; NP=/mnt/filesystem-g4/tracks/acp/eval/pair_slab19P2b_8gpu_038500
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key)
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
DATE=$(date +%Y%m%d); NAME=student_S5_pair38500_$DATE; PK=$HOME/acp_robot_candidates/pkg_S5_p38500
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_r5P.txt; }
fail() { st "FAILED: $*"; echo "$*" > $L/S5P.FAILED; exit 1; }
[ -f $P/actor.npz ] || fail "no desktop copy of pair $IT ($P)"
until $SSH $A "test -f $R/S5/TRAINED" 2>/dev/null; do
  $SSH $A "test -f $R/S5.FAILED" 2>/dev/null && fail "on node acp: $($SSH $A "cat $R/S5.FAILED")"
  sleep 120
done
mkdir -p $L/S5; rsync -a -e "$SSH" $A:$R/S5/ $L/S5/ || fail "pull S5"
st "S5 pulled: $(tr -d '\n ' < $L/S5/best.json | cut -c1-200)"
# package on the node (CPU, a few minutes) while the gate waits for the CPU lock
$SSH $A "mkdir -p $R/pkgsrc_S5 && cp $R/S5/student.pt $R/pkgsrc_S5/student_last.pt && cp $R/S5/last_state.pt $R/S5/best.json $R/S5/last.json $R/pkgsrc_S5/ && nohup bash /mnt/filesystem-g4/tracks/acp/students/kit_S/post_pkg_acp.sh $R/pkgsrc_S5 $NP $R/pkg_S5_p38500 > $R/pkg_S5.log 2>&1 &" || st "package start failed"
st "gate S5 (pair $IT) start"
bash $K/gate_S.sh $L/S5 $P $IT > $L/S5.gate.log 2>&1
st "GATE DONE S5: $(head -2 $L/S5/gate/VERDICT 2>/dev/null | tr '\n' ' ')"; touch $L/S5P.GATE_DONE
until $SSH $A "test -f $R/pkg_S5_p38500/PKG_DONE" 2>/dev/null; do sleep 60; done
mkdir -p $PK; rsync -a -e "$SSH" $A:$R/pkg_S5_p38500/ $PK/ || fail "pull package"
st "package: $(grep -c PASS $PK/checks.txt) PASS lines; $(grep -h 'PARITY\|PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-300)"
cp $P/tracker_ckpt_038500.pt $PK/ 2>/dev/null
st "A1 parity (ours_v4) start"
( cd $REPO && . eval/out/nist_v4_app_20261206/tools/env.sh && ACP_HANDOVER_DIR=$PK/pair ACPD_STUDENT=$PK/student.pt ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
  timeout 1800 nice -n 10 "$PY" $K/a1_parity_v4.py 20 ) > $PK/a1_parity_v4.txt 2>&1
st "A1 parity: $(grep -v Warning $PK/a1_parity_v4.txt | tail -2 | tr '\n' ' ' | cut -c1-250)"
echo "== deploy core parity (A1, ours_v4, desktop)" >> $PK/checks.txt; grep -v Warning $PK/a1_parity_v4.txt | tail -6 >> $PK/checks.txt
bash $K/s5/build_bundle_S5.sh S5 $PK $NAME > $L/S5.bundle.log 2>&1 || fail "bundle: $(tail -2 $L/S5.bundle.log)"
B=$HOME/acp_deploy_bundles/$NAME; st "bundle built: $B"
$SSH $A "mkdir -p /mnt/filesystem-g4/tracks/acp/robot_bundles" && rsync -a -e "$SSH" $B $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/ || fail "copy bundle"
lm=$(cd $B && find . -type f | sort | xargs md5sum | md5sum); rm5=$($SSH $A "cd /mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME && find . -type f | sort | xargs md5sum | md5sum")
[ "$lm" = "$rm5" ] && st "BUNDLE COPIED (md5 match): robot_bundles/$NAME" || st "BUNDLE COPY md5 MISMATCH"
touch $L/S5P.BUNDLE_DONE
# step-down / step-up student checks (S4's stepdown study, families incl. NIST and garage, student det + noisy, teacher det + noisy)
W=$L/S5/stepdown; mkdir -p $W
cat > $W/env.sh <<EOV
REPO=$REPO
PY=\$HOME/Projects/gwbc-x2/.venv/bin/python
PAIR=$P
STD=$P/tracker_ckpt_038500.pt
T=$REPO/eval/out/slab19D/stepdown/tools/stepdown.py
export ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=$L/S5/student.pt
EOV
. $W/env.sh; cd $REPO; LK=$REPO/eval/out/cpu_eval.lock; F=block_down,garage_route,garage_pad,nist_route,nist_pad,block_up,garage_up_route
exec 9>>$LK; st "stepdown: waiting for the CPU eval lock"; flock 9; st "stepdown: lock held"
for who in student teacher; do for md in det noisy; do
  SD_WHO=$who timeout 7200 nice -n 10 systemd-run --user --scope -q -p MemoryMax=36G $PY $T --family $F --pair $PAIR --std-ckpt $STD --mode $md --out $W/run/${who}_$md --episodes 20 --workers 8 > $W/run_${who}_$md.log 2>&1
  st "stepdown $who $md end rc=$? jobs=$(ls $W/run/${who}_$md/jobs 2>/dev/null | wc -l)"
done; done
flock -u 9; exec 9>&-
cd $REPO/eval/out/slab19D/stepdown/tools && timeout 3600 nice -n 10 $PY analyze.py $W/run/student_det $W/run/student_noisy $W/run/teacher_det $W/run/teacher_noisy --out $W/analysis.json > $W/analysis.log 2>&1
st "STEPDOWN DONE: $(tail -1 $W/analysis.log | cut -c1-200)"; st DONE; touch $L/S5P.DONE
