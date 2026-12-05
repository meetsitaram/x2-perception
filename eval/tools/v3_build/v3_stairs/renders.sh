#!/bin/bash
D=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205/tools
bash $D/rr.sh nosed_stairs_sup nosed_stairs_rail_L4_v2 0 5820
bash $D/rr.sh nosed_stairs_sup nosed_stairs_wall_L3_v0 7 6530
echo DONE > $D/RENDERS_STATUS
