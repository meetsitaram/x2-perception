#!/usr/bin/env bash
# Wedge face arcs for one pair, one lock hold: wedge_eps.py (33 new det episodes) then wedge_arcs.py (replay + panels + numbers) over
# those and the pair's broad_D NIST det episodes. Shared CPU eval lock (eval/out/cpu_eval.lock). Status OUT/STATUS, marker DONE/FAILED.
#   run_all.sh PAIR OUT BROAD_NIST_DET_DIR PNG MD
set -uo pipefail
PAIR=$1; O=$2; BR=$3; PNG=$4; MD=$5
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O; rm -f $O/DONE $O/FAILED
st() { echo "$(date -u +%FT%TZ) $*" > $O/STATUS; echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
st "waiting for the CPU eval lock"
exec 9>>$REPO/eval/out/cpu_eval.lock; flock 9
st "lock held, simulating"
timeout 5400 $PY $S/wedge_eps.py --pair $PAIR --out $O --workers 8 >> $O/eps.log 2>&1 || { st "FAILED eps"; touch $O/FAILED; exit 1; }
st "analysing"
timeout 3600 $PY $S/wedge_arcs.py --runs $O,$BR --out $PNG --md $MD --workers 8 >> $O/arcs.log 2>&1 || { st "FAILED arcs"; touch $O/FAILED; exit 1; }
st "DONE"; touch $O/DONE
