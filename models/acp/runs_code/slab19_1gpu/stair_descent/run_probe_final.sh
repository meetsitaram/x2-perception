#!/bin/bash
W=$HOME/acp_local/slab19SD; R=$HOME/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/models/acp/runs_code/slab19_1gpu/stair_descent
S=$HOME/acp_local/stepdown/run; P=$W/stepdown_P36750/run
nice -n 10 $HOME/Projects/gwbc-x2/.venv/bin/python $R/probe_SD.py --code $W/code --out $W/probe_final.json Dt_det=$S/teacher_det Dt_noisy=$S/teacher_noisy Ds_det=$S/student_det Ds_noisy=$S/student_noisy Pt_det=$P/teacher_det Pt_noisy=$P/teacher_noisy > $W/probe_final.log 2>&1
$HOME/acp_local/env/bin/python $R/table_SD.py $W/probe_final.json > $W/reward_table_SD.txt 2>&1
echo DONE >> $W/probe_final.log
