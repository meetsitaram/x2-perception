#!/usr/bin/env bash
# copy round 1 (S1 student + data_s1r / data_s1d episodes) to acp2's shared filesystem for round 2 (copies; nothing removed locally)
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; L=$HOME/acp_local/student_S
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
$SSH $A "mkdir -p $R/S1 $R/data_s1r $R/data_s1d $R/data_s2n/data"
rsync -a -e "$SSH" $L/S1/{student.pt,student_last.pt,last_state.pt,best_state.pt,best.json,last.json} $A:$R/S1/ || { echo FAILED S1 > $L/push_r1.status; exit 1; }
for d in data_s1r data_s1d; do rsync -a -e "$SSH" $L/$d/data $A:$R/$d/ || { echo "FAILED $d" > $L/push_r1.status; exit 1; }; done
echo "DONE $(date -u +%FT%TZ) $($SSH $A "ls $R/data_s1r/data | wc -l; ls $R/data_s1d/data | wc -l" | tr '\n' ' ')" > $L/push_r1.status
