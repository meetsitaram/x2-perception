#!/bin/bash
# v3b build (exact cylinders on the captured tiles); markers BUILD.DONE / BUILD.FAILED
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3b_cyl_20261205
PY=/home/stickbot/Projects/gwbc-x2/.venv/bin/python
rm -f $O/BUILD.*
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= FS_NOSED_JSON=/tmp/claude-1000/-home-stickbot--claude-spares-spare-qi3Bol/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/fsnosed/nosed_stairs.json
cd $O && timeout 5400 nice -n 10 $PY tools/build_v3_stairs.py $O > $O/logs/build.log 2>&1 && touch $O/BUILD.DONE || touch $O/BUILD.FAILED
