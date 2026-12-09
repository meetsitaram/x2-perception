#!/usr/bin/env bash
# Desktop half of S4 + R3 37,750 (2026-12-08 07:45 PT): gate padall only (10 x 5) on the desktop GPU in parallel, then the
# bundle student_S4_pair37750_<date> from node acp's package (after A1), copy to robot_bundles, then the score vs S4 + R 36,750 and the
# teacher. Progress every minute in ~/acp_local/student_S/status_r3_desktop.txt.
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K6=$REPO/models/acp_depth/kit_S/s6; L=$HOME/acp_local/student_S
A=$(bash $REPO/agentic/scripts/node_addr.sh acp); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp --key); SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15"
T=/mnt/filesystem-g4/tracks/acp; R=$T/students/student_S; NP=$T/eval/pair_slab19R3_8gpu_037750; P=$HOME/acp_robot_candidates/slab19R3_037750
TG=S4_R3_37750; NV=$REPO/eval/out/nist_v4_app_20261206; NAME=student_S4_pair37750_$(date +%Y%m%d); PK=$HOME/acp_robot_candidates/pkg_$TG
S4=$L/S4/student.pt; ST=$L/status_r3_desktop.txt; t0=$(date +%s)
st() { echo "$(date -u +%F_%T) $*" >> $ST; }
mkdir -p $P; rsync -a --exclude obs_full -e "$SSH" $A:$NP/ $P/ || { st "FAILED pair copy"; exit 1; }
st "start gate padall (pair copy $P)"
( while sleep 60; do g=""; for d in ${TG}_padall; do g="$g $d $(grep -h '^trial' $NV/$d/part_*.log 2>/dev/null | wc -l)"; done
  st "PROGRESS ($(( ($(date +%s) - t0) / 60 )) min): desktop gate trials:$g (of 50)"; [ -f $L/$TG.GATE_DESK_DONE ] && break; done ) &
systemd-run --user --scope -q -p MemoryMax=40G bash $K6/gate_split.sh $REPO $TG $S4 $P padall gpu > /dev/null 2>&1 & G1=$!
G2=""
wait $G1 $G2; touch $L/$TG.GATE_DESK_DONE; st "desktop gate: padall $(cat $NV/${TG}_padall/DONE $NV/${TG}_padall/FAILED 2>/dev/null)"
until $SSH $A "test -f $R/pkg_$TG/A1_DONE || test -f $R/$TG.PKG_FAILED" 2>/dev/null; do sleep 30; done
if $SSH $A "test -f $R/pkg_$TG/A1_DONE"; then
  mkdir -p $PK; rsync -a -e "$SSH" $A:$R/pkg_$TG/ $PK/; cp $NP/obs_full/obs_check.npz $P/ 2>/dev/null || rsync -a -e "$SSH" $A:$NP/obs_full/obs_check.npz $P/
  st "package + A1: $(grep -h 'PASS\|FAIL' $PK/checks.txt | tr '\n' ' ' | cut -c1-400)"
  bash $K6/build_bundle_R3.sh S4 $PK $NAME > $L/$TG.bundle.log 2>&1 || st "bundle FAILED: $(tail -2 $L/$TG.bundle.log)"
  B=$HOME/acp_deploy_bundles/$NAME; rsync -a -e "$SSH" $B $A:$T/robot_bundles/
  lm=$(cd $B && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum); rm5=$($SSH $A "cd $T/robot_bundles/$NAME && find . -type f | LC_ALL=C sort | xargs md5sum | md5sum")
  [ "$lm" = "$rm5" ] && st "BUNDLE $B copied (md5 match)" || st "BUNDLE copy md5 MISMATCH"
else st "no package (hand-over failed): no bundle"; fi
until $SSH $A "test -f $R/$TG.NODE_DONE" 2>/dev/null; do sleep 30; done
G=$L/$TG/gate; mkdir -p $G; F="--include=*/ --include=results.json --include=DONE --include=FAILED --exclude=* --prune-empty-dirs"
rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/nist_v4_app_20261206/${TG}_fixed/ $G/S4R3_fixed/
rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/nist_v4_app_20261206/${TG}_vary/ $G/S4R3_vary/
ln -sfn $NV/${TG}_padall $G/S4R3_padall
for v in fixed vary padall; do rsync -a $F -e "$SSH" $A:x2p_eval/eval/out/p2_nist150/R3_37750_$v/ $G/T_$v/; done
python3 - $G none > $G/gates.md 2>&1 <<'PY'
import json, glob, os, sys, collections
G, g2 = sys.argv[1:]

print("# S4 + R3 37,750 robot-mode NIST r3 (vs S4 + R2 37,500: 47 / 48 / 38 = 133; teacher T = R3 37,750 true maps)")
for t in ("S4R3", "T"):
    tot = 0; n = 0
    for v in ("fixed", "vary", "padall"):
        fn = "%s/%s_%s/run/results.json" % (G, t, v)
        if not os.path.exists(fn): print("%s %s: not available" % (t, v)); continue
        R = json.load(open(fn)); k = sum(r["headline_success"] for r in R); tot += k; n += len(R)
        c = collections.Counter()
        for r in R:
            if r["headline_success"]: continue
            w = r["waypoints"]; s = "B1" if 13 <= w <= 17 else "B2" if 18 <= w <= 22 else "other"
            c["%s %s %s" % (r.get("stopped_section"), s, r["reason"].split()[0].rstrip(":"))] += 1
        print("%s %s: %d/%d  fails %s" % (t, v, k, len(R), dict(c)))
    print("%s total: %d/%d" % (t, tot, n))
PY
[ -d $HOME/acp_deploy_bundles/$NAME ] && { cp $G/gates.md $HOME/acp_deploy_bundles/$NAME/reference/score_table.md; rsync -a -e "$SSH" $G/gates.md $A:$T/robot_bundles/$NAME/reference/score_table.md; }
st "GATE: $(grep total $G/gates.md | tr '\n' ' ')"; st DONE; touch $L/$TG.DONE
