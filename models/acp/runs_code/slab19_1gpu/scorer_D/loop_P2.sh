#!/usr/bin/env bash
# slab19P2 desktop scorer loop (unit slab19P2-scorer; 2026-12-07; a copy of loop_E.sh for phase 2). Every 10 min: pull acp2's DONE pairs
# eval/pair_slab19P2_8gpu_<it> (same filesystem as acp8) into ~/acp_local/slab19P2/eval; per pair, once:
#   1. broad_D.sh, cleanup ON (as trained): tag P<it> in eval/out/slab19D/broad (same families a-e, det + noisy as D)
#   2. broad_D.sh with BROAD_FH=raw (the raw mode of raw_D.sh / sim_D.py: planner targets straight to the tracker, as on the robot): tag
#      P<it>raw in eval/out/slab19D/broad_raw
#   3. the phase-2 metric of the training run around the checkpoint (p2_metric.py on runs/slab19P2_8gpu/metrics.jsonl, pulled read-only):
#      planner-vs-cleanup distance p50 / p90 per group, share moved, labels dropped -> eval/out/slab19P2/p2_<it>.md, p2_curve.png
#   4. eval/out/slab19P2/compare_P2_<it>.md: report_D.py rows "D <start>" (slab19D_8gpu start pair), "P2 <it> cleanup on", "P2 <it> RAW"
#      + the p2 block; arcs eval/out/slab19D/arcs/arcs_P2_<it>.png.
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; OR=$OD/broad_raw; OP=$REPO/eval/out/slab19P2; mkdir -p $O $OR $OP $OD/arcs
PY=$HOME/Projects/gwbc-x2/.venv/bin/python; E=$HOME/acp_local/slab19P2/eval; mkdir -p $E
RUN=/mnt/filesystem-g4/tracks/acp/runs/slab19P2_8gpu
log() { echo "$(date -u +%FT%TZ) loopP2 $*" >> $OP/scorer.log; }
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; SRC=/mnt/filesystem-g4/tracks/acp/eval
  timeout 300 rsync -a -e "$SSH" $A:$RUN/metrics.jsonl $A:$RUN/START_IT $E/ >> $OP/scorer.log 2>&1
  for d in $(timeout 60 $SSH $A "for d in $SRC/pair_slab19P2_8gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null); do
    t=$E/pair_slab19P2_${d##*_}; [ -f $t/DONE ] && continue
    timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/$d/ $t/ >> $OP/scorer.log 2>&1 || log "pull $d failed"
  done
  ST=$(cat $E/START_IT 2>/dev/null || echo 0)
  for P in $(ls -d $E/pair_slab19P2_[0-9]* 2>/dev/null); do
    [ -f $P/DONE ] || continue; n=$((10#${P##*_}))
    if [ ! -f $O/BROADD_DONE_P$n ] && [ ! -f $O/BROADD_FAILED_P$n ]; then
      log "scoring P2 $n (cleanup on)"; BROAD_CAPPED=1 bash $S/broad_D.sh $P $O P$n ${BROAD_WORKERS:-8} || { log "broad P $n FAILED"; continue; }
      bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $O P$n "P2 $n" $OD/arcs/arcs_P2_$n.png >> $OP/scorer.log 2>&1 || log "arcs P $n FAILED"
    fi
    if [ ! -f $OR/BROADD_DONE_P${n}raw ] && [ ! -f $OR/BROADD_FAILED_P${n}raw ]; then
      log "scoring P2 $n (RAW planner)"; BROAD_FH=raw BROAD_CAPPED=1 bash $S/broad_D.sh $P $OR P${n}raw ${BROAD_WORKERS:-8} || { log "broad P $n raw FAILED"; continue; }
    fi
    $PY $S/p2_metric.py $E/metrics.jsonl $OP $n >> $OP/scorer.log 2>&1 || log "p2 metric $n FAILED"
    if [ -f $O/BROADD_DONE_P$n ] && [ -f $OR/BROADD_DONE_P${n}raw ] && [ ! -f $OP/compare_P2_$n.md ]; then
      IT=(); [ -f $O/BROADD_DONE_D$ST ] && IT+=("D $ST (start, cleanup on)=$O/D$ST"); IT+=("P2 $n cleanup on=$O/P$n" "P2 $n RAW planner=$OR/P${n}raw")
      $PY $S/report_D.py $OP/compare_P2_$n.md "slab19P2 (phase 2, planner trained on rule-passing landings) at $n: cleanup on and RAW planner, beside the start" "${IT[@]}" >> $OP/scorer.log 2>&1 \
        && { echo; cat $OP/p2_$n.md; } >> $OP/compare_P2_$n.md || log "report P $n FAILED"
    fi
  done
  echo "$(date -u +%FT%TZ) last scored P2: $(ls $O/BROADD_DONE_P* 2>/dev/null | sed 's/.*_P//' | sort -n | tail -1); raw: $(ls $OR/BROADD_DONE_P* 2>/dev/null | sed 's/.*_P//' | sort -n | tail -1)" > $OP/STATUS
  sleep 600
done
