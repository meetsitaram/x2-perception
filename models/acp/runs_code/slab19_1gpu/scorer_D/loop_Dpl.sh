#!/usr/bin/env bash
# slab19D_pl desktop scorer loop (unit slab19Dpl-scorer; 2026-12-06): every 10 min, local pairs ~/acp_local/slab19Dpl/eval/pair_slab19Dpl_<it>
# with DONE -> broad_D.sh (same broad eval as D, tag P<it>, shared CPU eval lock) -> arcs -> eval/out/slab19D/compare_<it>.md with
# "D <it>" (acp2, frozen planner) beside "D_pl <it>" (desktop, planner trained) once both are scored (rewritten each poll).
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; mkdir -p $O $OD/arcs
PY=$HOME/Projects/gwbc-x2/.venv/bin/python; E=$HOME/acp_local/slab19Dpl/eval
log() { echo "$(date -u +%FT%TZ) loopPL $*" >> $OD/scorer_pl.log; }
log "start (pid $$)"
while true; do
  # 2026-12-06: the run moved to acp2 (runs/slab19Dpl_1gpu): pull its DONE pairs (shared filesystem, read-only, via acp2) into $E
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; SRC=/mnt/filesystem-g4/tracks/acp/eval
  for d in $(timeout 60 $SSH $A "for d in $SRC/pair_slab19Dpl_1gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null); do
    t=$E/pair_slab19Dpl_${d##*_}; [ -f $t/DONE ] && continue
    timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/$d/ $t/ >> $OD/scorer_pl.log 2>&1 || log "pull $d failed"
  done
  for P in $(ls -d $E/pair_slab19Dpl_[0-9]* 2>/dev/null); do
    [ -f $P/DONE ] || continue; n=$((10#${P##*_}))
    if [ ! -f $O/BROADD_DONE_P$n ] && [ ! -f $O/BROADD_FAILED_P$n ]; then
      log "scoring P $n"; BROAD_CAPPED=1 bash $S/broad_D.sh $P $O P$n ${BROAD_WORKERS:-8} || { log "broad P $n FAILED"; continue; }
      bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $O P$n "D_pl $n" $OD/arcs/arcs_pl_$n.png >> $OD/scorer_pl.log 2>&1 || log "arcs P $n FAILED"
    fi
    if [ -f $O/BROADD_DONE_P$n ] && [ ! -f $OD/compare_$n.md ]; then
      IT=(); [ -f $O/BROADD_DONE_D$n ] && IT+=("D $n (frozen planner)=$O/D$n"); IT+=("D_pl $n (planner trained)=$O/P$n")
      [ -f $O/BROADD_DONE_D$n ] && rm -f $OD/compare_$n.partial || touch $OD/compare_$n.partial
      $PY $S/report_D.py $OD/compare_$n.md "slab19D vs slab19D_pl at $n: frozen vs trained planner (families a-e, det + noisy)" "${IT[@]}" >> $OD/scorer_pl.log 2>&1
      [ -f $OD/compare_$n.partial ] && mv $OD/compare_$n.md $OD/compare_${n}_pl_only.md
    fi
  done
  echo "$(date -u +%FT%TZ) last scored P: $(ls $O/BROADD_DONE_P* 2>/dev/null | sed 's/.*_P//' | sort -n | tail -1)" > $OD/STATUS_pl
  sleep 600
done
