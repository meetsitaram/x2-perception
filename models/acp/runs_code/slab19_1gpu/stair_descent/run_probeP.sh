#!/bin/bash
W=$HOME/acp_local/slab19SD; S=$W/stepdown_P36750/run
echo "$(date -u +%FT%TZ) P start" >> $W/PROBE_STATUS
nice -n 10 $HOME/Projects/gwbc-x2/.venv/bin/python $HOME/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/models/acp/runs_code/slab19_1gpu/stair_descent/probe_SD.py --code $W/code --out $W/probe_P.json Pt_det=$S/teacher_det Pt_noisy=$S/teacher_noisy > $W/probe_P.log 2>&1
echo "$(date -u +%FT%TZ) P end rc=$?" >> $W/PROBE_STATUS
