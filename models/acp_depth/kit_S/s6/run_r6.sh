#!/usr/bin/env bash
# Desktop side of S6 (2026-12-08; S5's run_r5p.sh order changed for the morning deadline: bundle BEFORE the gate).
# Wait for node acp's S6/TRAINED -> pull S6 -> package on node acp (post_pkg_s6.sh; obs_check.npz from the pair's obs_full, waited for,
# never faked) -> A1 parity on ours_v4 (desktop) -> bundle ~/acp_deploy_bundles/student_S6_pair36750_<date> -> copy to robot_bundles
# (md5) -> gate: desktop fixed + padall here (CPU lock), node acp vary + pad (gate_node_s6.sh) -> score_s6.sh.
# Status ~/acp_local/student_S/status_r6.txt; markers S6.{BUNDLE_DONE,GATE_DONE,DONE,FAILED} there.
#   systemd-run --user --unit stu-r6 --collect -p MemoryMax=2G bash run_r6.sh
set -uo pipefail
IT=36750; REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K=$REPO/models/acp_depth/kit_S; K6=$K/s6
L=$HOME/acp_local/student_S; P=$HOME/acp_robot_candidates/slab19R_036750; NP=/mnt/filesystem-g4/tracks/acp/eval/pair_slab19R_8gpu_036750
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key)
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
NAME=student_S6_pair36750_$(date +%Y%m%d); PK=$HOME/acp_robot_candidates/pkg_S6_p36750; KN=/mnt/filesystem-g4/tracks/acp/students/kit_S/s6
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_r6.txt; }
fail() { st "FAILED: $*"; echo "$*" > $L/S6.FAILED; exit 1; }
[ -f $P/actor.npz ] || fail "no desktop copy of pair $IT ($P)"
st "waiting for S6/TRAINED on node acp"
until $SSH $A "test -f $R/S6/TRAINED" 2>/dev/null; do
  $SSH $A "test -f $R/S6.FAILED" 2>/dev/null && fail "on node acp: $($SSH $A "cat $R/S6.FAILED")"
  sleep 60
done
mkdir -p $L/S6; rsync -a -e "$SSH" $A:$R/S6/ $L/S6/ || fail "pull S6"
st "S6 pulled: $(tr -d '\n ' < $L/S6/best.json | cut -c1-200)"
$SSH $A "mkdir -p $R/pkgsrc_S6 && cp $R/S6/student.pt $R/pkgsrc_S6/student_last.pt && cp $R/S6/last_state.pt $R/S6/best.json $R/S6/last.json $R/pkgsrc_S6/ && nohup bash $KN/post_pkg_s6.sh $R/pkgsrc_S6 $NP $R/pkg_S6_p36750 > $R/pkg_S6.log 2>&1 &" || st "package start failed"
st "package started on node acp (waits for $NP/obs_full/obs_check.npz)"
until $SSH $A "test -f $R/pkg_S6_p36750/PKG_DONE || test -f $R/pkg_S6_p36750/PKG_FAILED" 2>/dev/null; do sleep 30; done
$SSH $A "test -f $R/pkg_S6_p36750/PKG_FAILED" && { st "PACKAGE FAILED: $($SSH $A "cat $R/pkg_S6_p36750/PKG_FAILED")  -> no bundle; gate continues"; NOBUNDLE=1; }
if [ -z "${NOBUNDLE:-}" ]; then
  mkdir -p $PK; rsync -a -e "$SSH" $A:$R/pkg_S6_p36750/ $PK/ || fail "pull package"
  cp -n $PK/pair/obs_check.npz $P/obs_check.npz
  st "package: $(grep -h 'PARITY\|PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-300)"
  cp $P/tracker_ckpt_036750.pt $PK/ 2>/dev/null
  st "A1 parity (ours_v4) start"
  ( cd $REPO && . eval/out/nist_v4_app_20261206/tools/env.sh && ACP_HANDOVER_DIR=$PK/pair ACPD_STUDENT=$PK/student.pt ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
    timeout 1800 nice -n 5 "$PY" $K/a1_parity_v4.py 20 ) > $PK/a1_parity_v4.txt 2>&1
  st "A1 parity: $(grep -v Warning $PK/a1_parity_v4.txt | tail -2 | tr '\n' ' ' | cut -c1-250)"
  echo "== deploy core parity (A1, ours_v4, desktop)" >> $PK/checks.txt; grep -v Warning $PK/a1_parity_v4.txt | tail -6 >> $PK/checks.txt
  bash $K6/build_bundle_S6.sh S6 $PK $NAME > $L/S6.bundle.log 2>&1 || fail "bundle: $(tail -2 $L/S6.bundle.log)"
  B=$HOME/acp_deploy_bundles/$NAME; st "bundle built: $B"
  $SSH $A "mkdir -p /mnt/filesystem-g4/tracks/acp/robot_bundles" && rsync -a -e "$SSH" $B $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/ || fail "copy bundle"
  lm=$(cd $B && find . -type f | sort | xargs md5sum | md5sum); rm5=$($SSH $A "cd /mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME && find . -type f | sort | xargs md5sum | md5sum")
  [ "$lm" = "$rm5" ] && st "BUNDLE COPIED (md5 match): robot_bundles/$NAME" || st "BUNDLE COPY md5 MISMATCH"
  touch $L/S6.BUNDLE_DONE
fi
# gate, desktop half (fixed + padall)
cd $REPO; NV=eval/out/nist_v4_app_20261206; O=$NV; W=$O; . $NV/tools/env.sh; cd $REPO; . $REPO/eval/out/watch_common.sh
source <(awk '/^merge\(\)/,/^}$/' $NV/tools/run.sh; awk '/^stu\(\)/,/^}$/' $NV/tools/run.sh)
STU_ENV="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=$L/S6/student.pt ACP_HANDOVER_DIR=$P"
st "gate desktop: waiting for the CPU lock"; cpu_lock "S6 gate fixed+padall (acp student agent)"; st "gate desktop: lock held"
for v in fixed padall; do
  [ -f $O/S6_R36750_$v/DONE ] && continue
  st "gate S6 $v start"
  systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 bash -c "$(declare -f stu merge); O=$O REPO=$REPO PY=$PY STU_ENV='$STU_ENV' stu S6_R36750 student $v"
  st "gate S6 $v end: $(python3 -c "import json;R=json.load(open('$O/S6_R36750_$v/run/results.json'));print(sum(r['headline_success'] for r in R),'/',len(R))" 2>&1 | tail -1)"
done
cpu_unlock
G=$L/S6/gate; mkdir -p $G/node $G/teacher
until $SSH $A "test -f $R/S6_GATE_NODE_DONE" 2>/dev/null; do sleep 60; done
F="--include=*/ --include=results.json --include=*.log --include=DONE --include=FAILED --exclude=* --prune-empty-dirs"
for v in vary pad; do rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/nist_v4_app_20261206/S6_R36750_$v $G/node/; done
for v in fixed vary padall; do rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/p2_nist150/R_36750_$v $G/teacher/; done
bash $K6/score_s6.sh > $L/S6.score.log 2>&1; st "GATE: $(grep '^S6 |' $G/gates_s6.md | tr '\n' ' ' | cut -c1-400)"
[ -n "${NOBUNDLE:-}" ] || { cp $G/gates_s6.md $HOME/acp_deploy_bundles/$NAME/reference/score_table.md; rsync -a -e "$SSH" $G/gates_s6.md $A:/mnt/filesystem-g4/tracks/acp/robot_bundles/$NAME/reference/score_table.md; }
touch $L/S6.GATE_DONE; st DONE; touch $L/S6.DONE
