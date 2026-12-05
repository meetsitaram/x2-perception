#!/bin/bash
# fix31 (2026-12-02): exports a deploy pair for every 500th checkpoint of fix31_1gpu (> 31,000) into $E/pair_gaitall_tg_1gpu_<it> (CPU, nice 19)
# with the flags file the run used (flags_file_used.txt); stops after DONE/FAILED of the run once nothing is left to export.
B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/gaitall_tg_1gpu; E=$B/eval
left(){ for c in $(ls $T/ckpt_*.pt 2>/dev/null); do i=$((10#$(basename $c .pt | sed s/ckpt_//))); [ $((i % 500)) = 0 ] && [ $i -gt $(cat $T/START_IT) ] \
  && [ ! -f $E/pair_gaitall_tg_1gpu_$(printf %06d $i)/DONE ] && [ ! -f $E/pair_gaitall_tg_1gpu_$(printf %06d $i)/.fail ] && echo x; done; }
while :; do
  for ck in $(ls $T/ckpt_*.pt 2>/dev/null); do
    it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 500)) = 0 ] || continue; [ $it -gt $(cat $T/START_IT) ] || continue
    D=$E/pair_gaitall_tg_1gpu_$(printf %06d $it); [ -f $D/DONE ] && continue; [ -f $D/.fail ] && continue
    sleep 30   # let the checkpoint finish writing
    FL=$(cat $T/flags_file_used.txt 2>/dev/null || echo $T/flags_fix31.env)
    echo "$(date -u +%FT%TZ) export $it ($FL)" >> $T/export.log
    PAIR_OUT=$D ACP_CODE=$T/code ACP_FLAGS_FILE=$FL nice -n 19 bash $T/code/ops/export_pair.sh $T $it >> $T/export.log 2>&1 \
      && echo "$(date -u +%FT%TZ) export $it ok" >> $T/progress.log || { touch $D/.fail; echo "$(date -u +%FT%TZ) export $it FAILED (export.log)" >> $T/progress.log; }
  done
  { [ -f $T/DONE ] || [ -f $T/FAILED ]; } && [ -z "$(left)" ] && break
  sleep 120
done
