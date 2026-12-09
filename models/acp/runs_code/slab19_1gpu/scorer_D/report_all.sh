#!/usr/bin/env bash
# (re)write eval/out/slab19D/primary_<IT>.md for a scored D pair (IT) or the reference table (IT = ref): checkpoint first, then the
# reference rows that exist (B 34,000, C 34,500, C 35,000), each det and noisy.
set -uo pipefail
IT=$1
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
ITEMS=""
if [ "$IT" != ref ]; then ITEMS="D $(printf "%'d" $IT)=$O/D$IT"; TITLE="slab19D $(printf "%'d" $IT): primary score = broad eval, families a-e (det + noisy)"
else TITLE="slab19D primary score: reference rows (families a-e, det + noisy)"; fi
for r in "B 34,000 (start of C)=B34000" "C 34,500=C34500" "C 35,000=C35000"; do
  [ -f $O/BROADD_DONE_${r#*=} ] && ITEMS="$ITEMS|${r%=*}=$O/${r#*=}"
done
IFS='|' read -ra A <<< "${ITEMS#|}"
$PY $S/report_D.py $OD/primary_$IT.md "$TITLE" "${A[@]}" > $O/report_$IT.log 2>&1 && echo "$(date -u +%FT%TZ) primary_$IT.md written" >> $O/broad_D.log
