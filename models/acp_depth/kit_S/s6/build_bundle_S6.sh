#!/usr/bin/env bash
# (S6 copy 2026-12-08 of s5/build_bundle_S5.sh: pair label slab19R_8gpu 36,750; files and layout unchanged)
# Deploy bundle of a stairs-round student (kit_S) + a slab19D / slab19P2b pair, layout as student_C_c_a_20261203 (made from
# ~/acp_deploy_bundles/build_student_bundle_pair.sh, 2026-12-07; user: "get the sim stack ready by morning"). Desktop only, no robot.
#   bash build_bundle_S.sh STUDENT_NAME PKG_DIR NAME     PKG_DIR = acp2 post_pkg output pulled to the desktop (student.onnx, student.pt,
#   checks.txt, best.json, last.json, pair/{actor.npz, adapter_card.json, meta.json, obs_check.npz, planner_attn.onnx, tracker.onnx})
set -euo pipefail
S=$1; PK=$2; NAME=$3
B=$HOME/acp_deploy_bundles/$NAME; OLD=$HOME/acp_deploy_bundles/student_C_c_a_20261203
WT=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
SD=$PK; P=$PK/pair
[ -s $SD/student.onnx ] && [ -s $SD/student.pt ] && [ -s $P/tracker.onnx ] || { echo "missing student.onnx / student.pt / pair/tracker.onnx in $PK"; exit 1; }
[ -e $B ] && [ -f $B/SHA256SUMS ] && { echo "$B exists (built earlier), kept"; exit 0; }
[ -e $B ] && { echo "$B exists"; exit 1; }
mkdir -p $B/models/acp $B/code/deploy/acp/acp_deploy $B/code/deploy/acp/robot $B/code/deploy/hiking/hiking_deploy $B/config $B/reference $B/dry_run
cp -p $SD/student.onnx $B/models/student_waist.onnx
cp -p $P/actor.npz $P/adapter_card.json $P/meta.json $P/obs_check.npz $P/planner_attn.onnx $P/tracker.onnx $B/models/acp/
for f in acp_deploy/node.py acp_deploy/__init__.py acp_deploy/core.py acp_deploy/release_hold.py robot/install_pair.sh; do cp -p $WT/deploy/acp/$f $B/code/deploy/acp/$f; done
cp -p $WT/deploy/hiking/hiking_deploy/pad.py $B/code/deploy/hiking/hiking_deploy/pad.py
cp -p $WT/deploy/acp/robot/ritual_start_x2perception.sh $B/reference/ritual_start_x2perception.sh.desktop_worktree
python3 - $WT/deploy/acp/robot/ritual_start_x2perception.sh $B/code/deploy/acp/robot/ritual_start_x2perception.sh $NAME <<'PY'
import sys, re
src, dst, name = sys.argv[1:]
s = open(src).read()
anchor = "--goal-len $GOAL_LEN 2>&1"
assert s.count(anchor) >= 1, "start script changed: node line anchor not found"
s = s.replace(anchor, "--goal-len $GOAL_LEN $NODE_EXTRA 2>&1")
block = ("# Bundle %s (slab19R_8gpu 36,750 pair + waist depth student): the turn-stick arguments of the 2026-12-03\n"
         "# gamepad sim (user: turn too sensitive). Needs the bundle's acp_deploy/node.py (--turn-expo / --turn-dead, 2026-12-03).\n"
         "# X2P_NODE_EXTRA= (set, empty) drops them.\n"
         'NODE_EXTRA="${X2P_NODE_EXTRA---bearing-max 1.0 --turn-expo 2.0 --turn-dead 0.12}"\n') % name
i = s.index("\nPY=$X2P_PY\n") + len("\nPY=$X2P_PY\n")
s = s[:i] + block + s[i:]
open(dst, "w").write(s)
PY
chmod +x $B/code/deploy/acp/robot/*.sh
cp -p $OLD/config/obs_config.json $B/config/obs_config.json
cp -p $OLD/NODE_ARGS.txt $B/NODE_ARGS.txt
cp -p $OLD/dry_run/pad_dry_run.txt $OLD/dry_run/analyse.py $B/dry_run/
sed "s|$OLD|$B|g" $OLD/dry_run/run_dry_run.sh > $B/dry_run/run_dry_run.sh
cp -p $SD/student.pt $B/reference/student_${S}_torchscript.pt
cp -p $SD/checks.txt $SD/best.json $SD/last.json $B/reference/ 2>/dev/null || true
cp -p $HOME/acp_local/student_S/$S/gate/gates.md $B/reference/score_table.md 2>/dev/null || true
cp -p $0 $B/reference/build_bundle_S.sh
( cd $WT && for f in deploy/acp/acp_deploy/node.py deploy/acp/acp_deploy/core.py deploy/acp/acp_deploy/__init__.py deploy/acp/acp_deploy/release_hold.py deploy/hiking/hiking_deploy/pad.py deploy/acp/robot/ritual_start_x2perception.sh deploy/acp/robot/install_pair.sh; do
    echo "$(sha256sum $f | cut -c1-64)  worktree  $f"; echo "$(git show HEAD:$f 2>/dev/null | sha256sum | cut -c1-64)  HEAD($(git rev-parse --short HEAD))  $f"; done ) > $B/reference/code_versions.sha256
(cd $B && find models config -type f | sort | xargs sha256sum > SHA256SUMS)
echo "built $B"
