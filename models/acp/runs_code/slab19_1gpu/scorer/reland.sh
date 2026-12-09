#!/usr/bin/env bash
# Re-analyse already-scored checkpoints with the step-down landing distances (user 2026-12-06), from their saved trajectories (no new
# simulation): analyze.py + report.py for every eval/out/slab19*/runs/<it>. Under the CPU eval lock, own cgroup (MemoryMax 20G).
#   bash reland.sh   -> score_<it>.md / .json rewritten in place; reland.log beside
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd); PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
exec 9>>$REPO/eval/out/cpu_eval.lock; flock 9
for O in $REPO/eval/out/slab19 $REPO/eval/out/slab19B; do
  for RUN in $O/runs/[0-9]*; do
    [ -d $RUN/traj ] || [ -f $RUN/analysis.json ] || continue; IT=$(basename $RUN)
    systemd-run --user --scope -q -p MemoryMax=20G nice -n 10 $PY $S/analyze.py $RUN $RUN/analysis --workers 8 > $RUN/reland_analyze.log 2>&1 || { echo "$O $IT analyze FAILED" >> $O/reland.log; continue; }
    BASE=$REPO/eval/out/slab19/runs/32500/analysis
    $PY $S/report.py $RUN/analysis.json $IT $O --base $BASE.json > $RUN/reland_report.log 2>&1 && echo "$O $IT ok" >> $O/reland.log || echo "$O $IT report FAILED" >> $O/reland.log
  done
done
