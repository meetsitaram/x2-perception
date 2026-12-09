#!/bin/bash
# slab19P2w desktop scorer (copy of loop_P2b.sh for slab19P2w2_8gpu (P2b ckpt 38,750 + fair wedge share), fallback slab19P2c_8gpu; unit slab19P2w-scorer; tags Pw<it>)
#  every 10 min: pull P2's and P2b's metrics.jsonl; merged curve (P2 rows up to P2b's START_IT, then P2b) -> eval/out/slab19P2b/p2_curve.png
#    + p2_<last it>.md (p2_metric.py), and the stair-alignment training metrics (sa_train.py) -> sa_train.md / sa_curve.png;
#  per pair pair_<run>_<it>: broad_D.sh cleanup on (tag Pb<it>) and RAW planner (Pb<it>raw), then compare_P2w_<it>.md = report_D rows
#    (P2 start pair if scored, P2b cleanup on, P2b RAW) + the p2 block + probe_SA.py stair yaw / lateral rows (D 36,000 / P2 start / P2b).
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd); SA=$S/../stair_align
OD=$REPO/eval/out/slab19D; O=$OD/broad; OR=$OD/broad_raw; OP=$REPO/eval/out/slab19P2w2; mkdir -p $O $OR $OP $OD/arcs
PY=$HOME/Projects/gwbc-x2/.venv/bin/python; E=$HOME/acp_local/slab19P2w2/eval; mkdir -p $E/P2 $E/run
RB=/mnt/filesystem-g4/tracks/acp/runs
log() { echo "$(date -u +%FT%TZ) loopP2w $*" >> $OP/scorer.log; }
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; SRC=/mnt/filesystem-g4/tracks/acp/eval
  NM=slab19P2w2_8gpu; timeout 60 $SSH $A "[ -f $RB/slab19P2c_8gpu/START_IT ]" 2>/dev/null && NM=slab19P2c_8gpu
  timeout 300 rsync -a -e "$SSH" $A:$RB/slab19P2_8gpu/metrics.jsonl $E/P2/ >> $OP/scorer.log 2>&1
  timeout 300 rsync -a -e "$SSH" $A:$RB/$NM/metrics.jsonl $A:$RB/$NM/START_IT $E/run/ >> $OP/scorer.log 2>&1
  SW=$(cat $E/run/START_IT 2>/dev/null || echo 0)
  if [ "$SW" -gt 0 ] && [ -f $E/run/metrics.jsonl ]; then
    { $PY -c "import json,sys; [sys.stdout.write(l) for l in open(sys.argv[1]) if l.strip() and json.loads(l).get('it',0) <= int(sys.argv[2])]" $E/P2/metrics.jsonl $SW; cat $E/run/metrics.jsonl; } > $E/merged.jsonl
    LAST=$(tail -n 1 $E/run/metrics.jsonl | grep -o '"it": [0-9]*' | grep -o '[0-9]*')
    [ -n "$LAST" ] && $PY $S/p2_metric.py $E/merged.jsonl $OP $LAST >> $OP/scorer.log 2>&1
    $PY $SA/sa_train.py $E/run/metrics.jsonl $OP "$NM from $SW" >> $OP/scorer.log 2>&1
  fi
  for d in $(timeout 60 $SSH $A "for d in $SRC/pair_${NM}_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null); do
    t=$E/pair_${NM%_8gpu}_${d##*_}; [ -f $t/DONE ] && continue
    timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/$d/ $t/ >> $OP/scorer.log 2>&1 || log "pull $d failed"
  done
  for P in $(ls -d $E/pair_${NM%_8gpu}_[0-9]* 2>/dev/null); do
    [ -f $P/DONE ] || continue; n=$((10#${P##*_})); T=Pw$n
    if [ ! -f $O/BROADD_DONE_$T ] && [ ! -f $O/BROADD_FAILED_$T ]; then
      log "scoring $NM $n (cleanup on)"; BROAD_CAPPED=1 bash $S/broad_D.sh $P $O $T ${BROAD_WORKERS:-8} || { log "broad $T FAILED"; continue; }
    fi
    if [ ! -f $OR/BROADD_DONE_${T}raw ] && [ ! -f $OR/BROADD_FAILED_${T}raw ]; then
      log "scoring $NM $n (RAW planner)"; BROAD_FH=raw BROAD_CAPPED=1 bash $S/broad_D.sh $P $OR ${T}raw ${BROAD_WORKERS:-8} || { log "broad $T raw FAILED"; continue; }
    fi
    if [ -f $O/BROADD_DONE_$T ] && [ -f $OR/BROADD_DONE_${T}raw ] && [ ! -f $OP/compare_P2w_$n.md ]; then
      $PY $S/p2_metric.py $E/merged.jsonl $OP $n >> $OP/scorer.log 2>&1
      IT=(); [ -f $O/BROADD_DONE_P$SW ] && IT+=("P2 $SW (start, cleanup on)=$O/P$SW"); IT+=("$NM $n cleanup on=$O/$T" "$NM $n RAW planner=$OR/${T}raw")
      $PY $S/report_D.py $OP/compare_P2w_$n.md "$NM (phase 2 + stair alignment) at $n: cleanup on and RAW planner, beside its start" "${IT[@]}" >> $OP/scorer.log 2>&1 \
        && { echo; cat $OP/p2_$n.md; echo; echo "### Stair yaw / lateral (probe_SA.py, det)"; echo
             TG="D36000"; [ -f $O/BROADD_DONE_P$SW ] && TG="$TG P$SW"; $PY $SA/probe_SA.py $O $TG $T | grep -v PROBE_SA_OK; } >> $OP/compare_P2w_$n.md || log "report $T FAILED"
    fi
  done
  echo "$(date -u +%FT%TZ) run $NM from $SW; last scored: $(ls $O/BROADD_DONE_Pw* 2>/dev/null | sed 's/.*_Pw//' | sort -n | tail -1); raw: $(ls $OR/BROADD_DONE_Pw* 2>/dev/null | sed 's/.*_Pw//' | sort -n | tail -1)" > $OP/STATUS
  sleep 600
done
