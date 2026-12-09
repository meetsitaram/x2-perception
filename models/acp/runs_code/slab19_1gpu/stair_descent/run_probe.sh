#!/bin/bash
# slab19SD reward-table replays (CPU, desktop). D 36,000 now; P 36,750 when its stepdown runs exist.
W=$HOME/acp_local/slab19SD; PY=$HOME/Projects/gwbc-x2/.venv/bin/python; R=$HOME/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/models/acp/runs_code/slab19_1gpu/stair_descent; S=$HOME/acp_local/stepdown/run
echo "$(date -u +%FT%TZ) D start" >> $W/PROBE_STATUS
nice -n 10 $PY $R/probe_SD.py --code $W/code --out $W/probe_D.json Dt_det=$S/teacher_det Dt_noisy=$S/teacher_noisy Ds_det=$S/student_det Ds_noisy=$S/student_noisy > $W/probe_D.log 2>&1
echo "$(date -u +%FT%TZ) D end rc=$?" >> $W/PROBE_STATUS
