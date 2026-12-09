#!/bin/bash
# slab19R / slab19RN pair exports on node acp (not acp8: training only; not acp2: RN trains there). = dev/slab19P2b/export_watch_P2b_acp2.sh
# with STEP (default 500) and this node's HOME. Waits for runs/<NAME>/START_IT, exports every STEP-th checkpoint after START into
# eval/pair_<NAME>_<it> (CPU, handover limit 3 h); ends after DONE / FAILED once nothing is left. Keeps every checkpoint.
# usage (acp, uid 1001): tmux new -d -s <NAME>_export "bash export_watch_R.sh <NAME> [STEP]"
NM=${1:?run name}; STEP=${2:-500}; B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/$NM; E=$B/eval
while [ ! -f $T/START_IT ]; do [ -f $B/dev/slab19R/DISARM_EXPORT_$NM ] && exit 0; sleep 60; done
echo "$(date -u +%FT%TZ) [acp] export watcher on (every $STEP)" >> $T/export.log
left(){ for c in $(ls $T/ckpt_[0-9]*.pt 2>/dev/null); do i=$((10#$(basename $c .pt | sed s/ckpt_//))); [ $((i % STEP)) = 0 ] && [ $i -gt $(cat $T/START_IT) ] \
  && [ ! -f $E/pair_${NM}_$(printf %06d $i)/DONE ] && [ ! -f $E/pair_${NM}_$(printf %06d $i)/.fail ] && echo x; done; }
while :; do
  for ck in $(ls $T/ckpt_[0-9]*.pt 2>/dev/null); do
    it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % STEP)) = 0 ] || continue; [ $it -gt $(cat $T/START_IT) ] || continue
    D=$E/pair_${NM}_$(printf %06d $it); [ -f $D/DONE ] && continue; [ -f $D/.fail ] && continue
    sleep 30
    FL=$(cat $T/flags_file_used.txt 2>/dev/null || ls $T/flags_*.env | head -1)
    echo "$(date -u +%FT%TZ) [acp] export $it ($FL)" >> $T/export.log
    HANDOVER_TIMEOUT=10800 PAIR_OUT=$D ACP_CODE=$T/code ACP_FLAGS_FILE=$FL nice -n 10 bash $T/code/ops/export_pair.sh $T $it >> $T/export.log 2>&1 \
      && echo "$(date -u +%FT%TZ) [acp] export $it ok" >> $T/progress.log || { touch $D/.fail; echo "$(date -u +%FT%TZ) [acp] export $it FAILED (export.log)" >> $T/progress.log; }
  done
  { [ -f $T/DONE ] || [ -f $T/FAILED ]; } && [ -z "$(left)" ] && break
  sleep 120
done
echo "$(date -u +%FT%TZ) [acp] export watcher end" >> $T/export.log
