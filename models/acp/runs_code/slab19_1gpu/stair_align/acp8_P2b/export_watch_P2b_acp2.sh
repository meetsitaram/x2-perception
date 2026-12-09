#!/bin/bash
# slab19P2b / P2c pair exports on acp2 (export_watch_P2_acp2.sh with the run name as $1) (coordinator 2026-12-07: acp8's CPU is saturated by training, FINDINGS X23; = runs/slab19D_8gpu/
# export_watch_acp2.sh for the phase-2 run). Waits for runs/slab19P2_8gpu/START_IT (written by launchP2.sh on acp8), then exports every
# 250th checkpoint after START into eval/pair_slab19P2_8gpu_<it> (CPU, uid 1001, handover limit 3 h); ends after the run's DONE / FAILED
# once nothing is left. acp2: sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/var/tmp/acp2home tmux new -d -s slab19P2_export_acp2 "bash <this>"
export HOME=/var/tmp/acp2home
NM=${1:?run name}; B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/$NM; E=$B/eval
while [ ! -f $T/START_IT ]; do [ -f $B/dev/slab19P2b/DISARM_EXPORT_$NM ] && exit 0; sleep 60; done
echo "$(date -u +%FT%TZ) [acp2] export watcher on" >> $T/export.log
left(){ for c in $(ls $T/ckpt_[0-9]*.pt 2>/dev/null); do i=$((10#$(basename $c .pt | sed s/ckpt_//))); [ $((i % 250)) = 0 ] && [ $i -gt $(cat $T/START_IT) ] \
  && [ ! -f $E/pair_${NM}_$(printf %06d $i)/DONE ] && [ ! -f $E/pair_${NM}_$(printf %06d $i)/.fail ] && echo x; done; }
while :; do
  for ck in $(ls $T/ckpt_[0-9]*.pt 2>/dev/null); do
    it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 250)) = 0 ] || continue; [ $it -gt $(cat $T/START_IT) ] || continue
    D=$E/pair_${NM}_$(printf %06d $it); [ -f $D/DONE ] && continue; [ -f $D/.fail ] && continue
    sleep 30
    FL=$(cat $T/flags_file_used.txt 2>/dev/null || echo $T/flags_slab19P2.env)
    echo "$(date -u +%FT%TZ) [acp2] export $it ($FL)" >> $T/export.log
    HANDOVER_TIMEOUT=10800 PAIR_OUT=$D ACP_CODE=$T/code ACP_FLAGS_FILE=$FL nice -n 10 bash $T/code/ops/export_pair.sh $T $it >> $T/export.log 2>&1 \
      && echo "$(date -u +%FT%TZ) [acp2] export $it ok" >> $T/progress.log || { touch $D/.fail; echo "$(date -u +%FT%TZ) [acp2] export $it FAILED (export.log)" >> $T/progress.log; }
  done
  { [ -f $T/DONE ] || [ -f $T/FAILED ]; } && [ -z "$(left)" ] && break
  sleep 120
done
echo "$(date -u +%FT%TZ) [acp2] export watcher end" >> $T/export.log
