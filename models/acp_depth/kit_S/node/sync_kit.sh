#!/usr/bin/env bash
# Build / refresh acp2's kit_S: code + the NIST r3 course ours_v4 with the student route files (coordinator 2026-12-07 ~09:40 UTC: "local only" = no tracked / published files; the r3 tile is on the shared filesystem already).
set -euo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; T=/mnt/filesystem-g4/tracks/acp; KS=$T/students/kit_S
$SSH $A "mkdir -p $KS/repo/models/acp_depth $T/evalkit/assets/extended_v5_train && [ -d $KS/repo/eval ] || cp -a $T/students/kit_C/repo/. $KS/repo/"
rsync -a --exclude out/ --exclude data/apparatus/ours/ --exclude data/apparatus/ours_v2/ --exclude data/apparatus/ours_v2_nosed/ --exclude __pycache__ -e "$SSH" $REPO/eval/ $A:$KS/repo/eval/
rsync -a --exclude __pycache__ -e "$SSH" $REPO/config/ $A:$KS/repo/config/
rsync -a -e "$SSH" $REPO/models/acp_depth/{collect.py,train_fine.py,fine_student.py,train.py,student.py} $A:$KS/repo/models/acp_depth/
rsync -a -e "$SSH" $REPO/models/acp_depth/kit_S/node/ $REPO/models/acp_depth/kit_C/exclude_C.json $A:$KS/
rsync -a -e "$SSH" $HOME/Projects/terrain-park/terrains/extended_v5_train/{home_stairs.json,home_stairs.npz,materials.json} $A:$T/evalkit/assets/extended_v5_train/
$SSH $A "ls $KS/repo/eval/data/apparatus; grep -c fetch_remote $KS/repo/models/acp_depth/train_fine.py"
