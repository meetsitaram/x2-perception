#!/usr/bin/env bash
# wedge_eps.py WITHOUT the shared CPU eval lock (2026-12-07 slab19W: the lock queue was hours long; run capped by its own cgroup, 6 workers, nice).
#   systemd-run --user --unit=wedgeW-eps -p MemoryMax=30G -p MemorySwapMax=0 -p CPUQuota=600% bash run_eps_nolock.sh PAIR OUT
set -uo pipefail
PAIR=$1; O=$2
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O; rm -f $O/DONE $O/FAILED
echo "$(date -u +%FT%TZ) simulating" > $O/STATUS
timeout 7200 nice -n 5 $PY $S/wedge_eps.py --pair $PAIR --out $O --workers 6 > $O/eps.log 2>&1 \
  && { echo "$(date -u +%FT%TZ) DONE" > $O/STATUS; touch $O/DONE; } || { echo "$(date -u +%FT%TZ) FAILED" > $O/STATUS; touch $O/FAILED; }
