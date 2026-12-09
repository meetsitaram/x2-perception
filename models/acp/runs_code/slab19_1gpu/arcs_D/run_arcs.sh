#!/usr/bin/env bash
# Arc panels for one pair's slab19D det episodes (arcs_D.py), under the shared CPU eval lock (eval/out/cpu_eval.lock). CPU only.
#   run_arcs.sh BASE TAG LABEL OUT_PNG [MD]
#   BASE/TAG/{slab,fam}/det + BASE/TAG_{slabside,fam}_det_swings.json: scorer_D/broad_D.sh output (BASE eval/out/slab19D/broad, TAG D<it>)
#   or arcs_D/sim_det.sh output. Writes OUT_PNG, OUT_PNG%.png.json (numbers), OUT_PNG%.png.pkl (cache); appends the table to MD if given.
#   For a slab19D pair after primary_D.sh:  bash run_arcs.sh $REPO/eval/out/slab19D/broad D$IT "D $IT" $REPO/eval/out/slab19D/arcs/arcs_$IT.png
set -uo pipefail
BASE=$1; TAG=$2; LABEL=$3; OUT=$4; MD=${5:-}
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p "$(dirname "$OUT")"
L=$(dirname "$OUT")/arcs.log
echo "$(date -u +%FT%TZ) $TAG waiting for the CPU eval lock" >> $L
exec 9>>$REPO/eval/out/cpu_eval.lock; flock 9
echo "$(date -u +%FT%TZ) $TAG lock held" >> $L
timeout 3600 $PY $S/arcs_D.py --base $BASE --tag $TAG --label "$LABEL" --out $OUT --json ${OUT%.png}.json --cache ${OUT%.png}.pkl \
  ${MD:+--md $MD} --workers ${ARCS_WORKERS:-8} >> $L 2>&1 && echo "$(date -u +%FT%TZ) $TAG DONE $OUT" >> $L || { echo "$(date -u +%FT%TZ) $TAG FAILED" >> $L; exit 1; }
