#!/usr/bin/env bash
# slab19D primary score for one D pair: broad_D.sh (families a-e, det + noisy) then eval/out/slab19D/primary_<it>.md with reference rows
# (B 34,000 = slab19C's start, C 34,500, C 35,000 when scored: run once with ref_D.sh). Called by loop_D.sh inside the slab19D-scorer unit.
#   primary_D.sh IT PAIR_DIR
set -uo pipefail
IT=$1; PAIR=$2
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; mkdir -p $O
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
bash $S/broad_D.sh $PAIR $O D$IT ${BROAD_WORKERS:-8} || exit 1
bash $S/report_all.sh $IT
