#!/usr/bin/env bash
# slab19D broad eval with foothold cleanup OFF (BROAD_FH=raw: the planner's raw targets go straight to the tracker, as on the robot),
# for one pair, then the side-by-side report (cleanup on = the pair's primary run in eval/out/slab19D/broad) and the raw arcs sheet.
# Same families, episodes, modes and analysis as broad_D.sh / primary_D.sh; only the adapter differs (course.py "raw").
#   raw_D.sh IT PAIR_DIR        (run inside a capped unit: BROAD_CAPPED=1)
# -> eval/out/slab19D/broad_raw/D<IT>raw/..., eval/out/slab19D/raw_<IT>_report.md (report_D.py, both rows),
#    eval/out/slab19D/arcs/arcs_raw_<IT>.png (+ .json), marker eval/out/slab19D/broad_raw/RAW_DONE_<IT> or RAW_FAILED_<IT>
set -uo pipefail
IT=$1; PAIR=$2
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad_raw; mkdir -p $O
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export BROAD_FH=raw
echo "$(date -u +%FT%TZ) raw $IT start ($PAIR)" > $O/STATUS_$IT
bash $S/broad_D.sh $PAIR $O D${IT}raw ${BROAD_WORKERS:-8} || { echo "$(date -u +%FT%TZ) broad FAILED" >> $O/STATUS_$IT; touch $O/RAW_FAILED_$IT; exit 1; }
echo "$(date -u +%FT%TZ) broad done" >> $O/STATUS_$IT
$PY $S/report_D.py $OD/raw_${IT}_report.md "slab19D $IT: foothold cleanup ON (primary) vs RAW planner (as on the robot)" \
  "D $IT cleanup on=$OD/broad/D$IT" "D $IT RAW=$O/D${IT}raw" > $O/report_$IT.log 2>&1 || echo "$(date -u +%FT%TZ) report FAILED" >> $O/STATUS_$IT
bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $O D${IT}raw "D $IT RAW planner" $OD/arcs/arcs_raw_$IT.png \
  || { echo "$(date -u +%FT%TZ) arcs FAILED" >> $O/STATUS_$IT; touch $O/RAW_FAILED_$IT; exit 1; }
echo "$(date -u +%FT%TZ) DONE" >> $O/STATUS_$IT
touch $O/RAW_DONE_$IT
