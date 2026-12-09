#!/usr/bin/env bash
# Desktop side of a generic round K (2026-12-07; the NIST share is collected on acp2 now, kit_S/node/run_Sk_node.sh): wait for acp2's
# S<K>/TRAINED (or S<K>.YIELDED / S<K>.FAILED), pull S<K>, gate it on ours_v4 with the round's pair (CPU eval lock).
#   systemd-run --user --unit stu-r<K> --collect -p MemoryMax=2G bash run_rk.sh K PAIR_IT
set -uo pipefail
KR=$1; IT=$2
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; K=$REPO/models/acp_depth/kit_S
L=$HOME/acp_local/student_S; P=$HOME/acp_robot_candidates/slab19D_$IT
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_r$KR.txt; }
[ -f $P/actor.npz ] || { st "FAILED: no desktop copy of pair $IT ($P)"; exit 1; }
until $SSH $A "test -f $R/S$KR/TRAINED" 2>/dev/null; do
  $SSH $A "test -f $R/S$KR.YIELDED" 2>/dev/null && { st "acp2 yielded (S$KR.YIELDED): no gate"; exit 0; }
  $SSH $A "test -f $R/S$KR.FAILED" 2>/dev/null && { st "FAILED on acp2: $($SSH $A "cat $R/S$KR.FAILED")"; exit 1; }
  sleep 120
done
mkdir -p $L/S$KR; rsync -a -e "$SSH" $A:$R/S$KR/ $L/S$KR/ || { st "FAILED: pull S$KR"; exit 1; }
st "S$KR pulled: $(tr -d '\n ' < $L/S$KR/best.json | cut -c1-200)"; st "gate S$KR (pair $IT) start"
bash $K/gate_S.sh $L/S$KR $P $IT > $L/S$KR.gate.log 2>&1
st "gate S$KR: $(head -2 $L/S$KR/gate/VERDICT 2>/dev/null | tr '\n' ' ')"; st DONE
