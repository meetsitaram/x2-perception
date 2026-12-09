#!/usr/bin/env bash
# Pull (read-only) a seeded random subset of the lineage's old student data sets from acp2 + the C_d init state (student stairs round 1).
# Disk on the desktop is ~10 GB free (2026-12-07): N files per set (default 150 of ~1,000; ~0.23 GB per set).
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; N=${N:-150}; O=$HOME/acp_local/student_S/old
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; T=/mnt/filesystem-g4/tracks/acp/runs
mkdir -p $O/C_d
timeout 600 rsync -a -e "$SSH" $A:$T/student_Cd_1gpu/C_d/last_state.pt $A:$T/student_Cd_1gpu/C_d/student_last.pt $A:$T/student_Cd_1gpu/C_d/last.json $O/C_d/ || { echo FAILED C_d > $O/STATUS; exit 1; }
for s in student_C_1gpu/data_r1 student_C_1gpu/data_d1 student_C_1gpu/data_d2 student_Cd_1gpu/data_e1 student_Cd_1gpu/data_e2 student_Cd_1gpu/data_e3; do
  n=$(basename $s); mkdir -p $O/$n
  timeout 120 $SSH $A "ls $T/$s/data" | grep npz | sort | shuf -n $N --random-source=<(yes 42) > $O/$n.list
  timeout 1800 rsync -a --files-from=$O/$n.list -e "$SSH" $A:$T/$s/data/ $O/$n/ || { echo "FAILED $n" > $O/STATUS; exit 1; }
  echo "$(date -u +%FT%TZ) $n $(ls $O/$n | wc -l) files $(du -sh $O/$n | cut -f1)" >> $O/STATUS
done
echo DONE >> $O/STATUS
