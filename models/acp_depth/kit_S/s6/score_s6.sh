#!/usr/bin/env bash
# S6 gate table (2026-12-08): robot-mode NIST r3 150 for S6 + R 36,750 vs the teacher R 36,750 (perfect maps) and S4 + D 36,000, both
# protocols: new = fixed + vary + padall (every pad trial pad-driven; the teacher's 134/150), old = fixed + vary + pad (S4's gate, 117/150).
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; NV=$REPO/eval/out/nist_v4_app_20261206; G=$HOME/acp_local/student_S/S6/gate
K=$REPO/models/acp_depth/kit_S/s6; mkdir -p $G/new $G/old
ln -sfn $NV/S6_R36750_fixed $G/new/S6_fixed; ln -sfn $G/node/S6_R36750_vary $G/new/S6_vary; ln -sfn $NV/S6_R36750_padall $G/new/S6_padall
ln -sfn $NV/S6_R36750_fixed $G/old/S6_fixed; ln -sfn $G/node/S6_R36750_vary $G/old/S6_vary; ln -sfn $G/node/S6_R36750_pad $G/old/S6_pad
S4=$HOME/acp_local/student_S/S4/gate
ln -sfn $S4/S_fixed $G/new/S4_fixed; ln -sfn $S4/S_vary $G/new/S4_vary; ln -sfn $NV/S4_D36000_padall $G/new/S4_padall
ln -sfn $S4/S_fixed $G/old/S4_fixed; ln -sfn $S4/S_vary $G/old/S4_vary; ln -sfn $S4/S_pad $G/old/S4_pad
for v in fixed vary padall; do ln -sfn $G/teacher/R_36750_$v $G/new/T_$v; done
{ echo "# S6 gate $(date -u +%FT%TZ) (robot mode: waist D435 depth student, noise, 60-120 ms delay; teacher T = R 36,750 on true maps)"
  echo "## new protocol (fixed + vary + padall)"; python3 $K/wedge_split.py $G/new S6 S4 T 2>&1
  echo "## old protocol (fixed + vary + pad, S4's gate)"; python3 $K/wedge_split.py $G/old S6 S4 2>&1
  echo "## per variant (headline success / 50)"
  for d in $G/new/* $G/old/S6_pad $G/old/S4_pad; do printf "%s: " $(basename $d); python3 -c "import json,sys;R=json.load(open(sys.argv[1]));print(sum(r['headline_success'] for r in R),'/',len(R))" $d/run/results.json 2>&1 | tail -1; done
} > $G/gates_s6.md
cat $G/gates_s6.md
