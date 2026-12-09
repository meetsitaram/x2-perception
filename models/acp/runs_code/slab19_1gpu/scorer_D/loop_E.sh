#!/usr/bin/env bash
# slab19E desktop scorer loop (unit slab19E-scorer; 2026-12-07, a copy of the slab19D-planner-trained loop for E): every 10 min, pull acp2's
# DONE pairs eval/pair_slab19E_1gpu_<it> into ~/acp_local/slab19E/eval -> broad_D.sh (same broad eval as D, tag E<it>, shared CPU eval lock;
# analyze_D also writes the NIST toe-past-nose metric) -> arcs (incl. the NIST open-stair panel) eval/out/slab19D/arcs/arcs_E_<it>.png ->
# eval/out/slab19D/compare_E_<it>.md with "D <it>" (slab19D_8gpu, if scored) beside "E <it>".
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; mkdir -p $O $OD/arcs
PY=$HOME/Projects/gwbc-x2/.venv/bin/python; E=$HOME/acp_local/slab19E/eval; mkdir -p $E
log() { echo "$(date -u +%FT%TZ) loopE $*" >> $OD/scorer_E.log; }
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; SRC=/mnt/filesystem-g4/tracks/acp/eval
  for d in $(timeout 60 $SSH $A "for d in $SRC/pair_slab19E_1gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null); do
    t=$E/pair_slab19E_${d##*_}; [ -f $t/DONE ] && continue
    timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/$d/ $t/ >> $OD/scorer_E.log 2>&1 || log "pull $d failed"
  done
  for P in $(ls -d $E/pair_slab19E_[0-9]* 2>/dev/null); do
    [ -f $P/DONE ] || continue; n=$((10#${P##*_}))
    if [ ! -f $O/BROADD_DONE_E$n ] && [ ! -f $O/BROADD_FAILED_E$n ]; then
      log "scoring E $n"; BROAD_CAPPED=1 bash $S/broad_D.sh $P $O E$n ${BROAD_WORKERS:-8} || { log "broad E $n FAILED"; continue; }
      bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $O E$n "E $n" $OD/arcs/arcs_E_$n.png >> $OD/scorer_E.log 2>&1 || log "arcs E $n FAILED"
    fi
    if [ -f $O/BROADD_DONE_E$n ] && [ ! -f $OD/compare_E_$n.md ]; then
      IT=(); [ -f $O/BROADD_DONE_D$n ] && IT+=("D $n=$O/D$n"); IT+=("E $n (toe under nose + 4x4 face line)=$O/E$n")
      $PY $S/report_D.py $OD/compare_E_$n.partial.md "slab19E at $n (beside slab19D_8gpu at $n if scored; families a-e, det + noisy)" "${IT[@]}" >> $OD/scorer_E.log 2>&1
      [ -f $O/BROADD_DONE_D$n ] && mv $OD/compare_E_$n.partial.md $OD/compare_E_$n.md
    fi
  done
  echo "$(date -u +%FT%TZ) last scored E: $(ls $O/BROADD_DONE_E* 2>/dev/null | sed 's/.*_E//' | sort -n | tail -1)" > $OD/STATUS_E
  sleep 600
done
