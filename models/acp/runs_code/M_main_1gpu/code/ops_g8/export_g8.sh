#!/usr/bin/env bash
# 8-GPU node copy of export_s3v5.sh (2026-11-30): CPUs 128-191, no GPU.
# 2026-11-30: one export at a time (flock) with 4 threads: seven parallel hand-over checks at 127 threads each starved the evals.
# Export loop for runs/s3_v5 (tmux acp-export): a pair (actor.npz + planner ONNX + card) for every checkpoint at a multiple of
# EXPORT_EVERY iterations (absolute numbers: checkpoints are written at multiples of 250). Fix of 2026-11-27: the first loop counted
# from the start iteration 26,592 and matched no checkpoint.
T=/mnt/filesystem-g4/tracks/acp; NAME=${RUN_NAME:-s3_v5}; RUN=$T/runs/$NAME; EVERY=${EXPORT_EVERY:-500}   # RUN_NAME=s3_v6 for the next run
while true; do
  for CK in $(ls $RUN/ckpt_*.pt 2>/dev/null | sort); do
    IT=$((10#$(basename $CK .pt | cut -d_ -f2))); [ $((IT % EVERY)) -ne 0 ] && continue
    D=$T/eval/pair_${NAME}_$(printf %06d $IT); { [ -f $D/DONE ] || [ -f $D/EXPORT_FAILED ]; } && continue
    [ $(( $(date +%s) - $(stat -c %Y $CK) )) -lt 60 ] && continue
    echo "$(date -u +%FT%TZ) export $IT" >> $T/eval/export_$NAME.log
    flock /opt/acp_home/export.lock timeout 3600 nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 ACP_CODE=${ACP_CODE:-$T/code} bash $T/code/ops/export_pair.sh $RUN $IT >> $T/eval/export_$NAME.log 2>&1 \
      || { mkdir -p $D; echo "export failed rc $?" > $D/EXPORT_FAILED; }
  done
  sleep 300
done
