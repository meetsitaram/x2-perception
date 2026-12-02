#!/bin/bash
# exports a deploy pair for every 500th checkpoint of smpf_1gpu into $E/pair_smpf_1gpu_<it> (CPU, nice 19); stops after DONE/FAILED of the run
B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/smpf_1gpu; E=$B/eval
while :; do
  for ck in $(ls $T/ckpt_*.pt 2>/dev/null); do
    it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 500)) = 0 ] || continue; [ $it -gt 31000 ] || continue
    D=$E/pair_smpf_1gpu_$(printf %06d $it); [ -f $D/DONE ] && continue; [ -f $D/.fail ] && continue
    sleep 30   # let the checkpoint finish writing
    echo "$(date -u +%FT%TZ) export $it" >> $T/export.log
    PAIR_OUT=$D ACP_CODE=$T/code ACP_FLAGS_FILE=$T/flags_smpf.env nice -n 19 bash $T/code/ops/export_pair.sh $T $it >> $T/export.log 2>&1 \
      && echo "$(date -u +%FT%TZ) export $it ok" >> $T/progress.log || { touch $D/.fail; echo "$(date -u +%FT%TZ) export $it FAILED (export.log)" >> $T/progress.log; }
  done
  { [ -f $T/DONE ] || [ -f $T/FAILED ]; } && [ -z "$(ls $T/ckpt_*.pt 2>/dev/null | while read c; do i=$((10#$(basename $c .pt|sed s/ckpt_//))); [ $((i%500)) = 0 ] && [ $i -gt 31000 ] && [ ! -f $E/pair_smpf_1gpu_$(printf %06d $i)/DONE ] && [ ! -f $E/pair_smpf_1gpu_$(printf %06d $i)/.fail ] && echo x; done)" ] && break
  sleep 120
done
