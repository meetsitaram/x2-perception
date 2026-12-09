#!/usr/bin/env bash
# wedge_eps.py under the shared CPU eval lock (eval/out/cpu_eval.lock); status file OUT/STATUS; marker OUT/DONE or OUT/FAILED.
#   run_eps.sh PAIR OUT [ONLY]   (run inside: systemd-run --user --unit=wedgeD-eps -p MemoryMax=40G -p MemorySwapMax=0 -p CPUQuota=800% bash run_eps.sh ...)
set -uo pipefail
PAIR=$1; O=$2; ONLY=${3:-}
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O; rm -f $O/DONE $O/FAILED
echo "$(date -u +%FT%TZ) waiting for the CPU eval lock" > $O/STATUS
exec 9>>$REPO/eval/out/cpu_eval.lock; flock 9
echo "$(date -u +%FT%TZ) lock held, simulating" > $O/STATUS
timeout 5400 $PY $S/wedge_eps.py --pair $PAIR --out $O --workers 8 ${ONLY:+--only $ONLY} > $O/eps.log 2>&1 \
  && { echo "$(date -u +%FT%TZ) DONE" > $O/STATUS; touch $O/DONE; } || { echo "$(date -u +%FT%TZ) FAILED" > $O/STATUS; touch $O/FAILED; }
