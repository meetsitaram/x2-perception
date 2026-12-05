#!/usr/bin/env bash
# Export loop of the fresh run (LAUNCH agent, 2026-11-30): ops_g8/export_g8.sh with the run's FROZEN export_pair.sh and its flags file
# (ACP_FLAGS_FILE: the hand-over's obs_check is recorded on the foot ring / box contact the run trained with). CPU only, one export at a
# time on the node (flock). Started by fresh_run.sh as unit acp-export-<run> (aux slice):
#   T=... RUN_NAME=s3_fresh1 EXPORT_EVERY=250 ACP_CODE=<code_frozen> ACP_FLAGS_FILE=<flags.env> bash fresh_export.sh
# Pairs: $T/eval/pair_<run>_<it>/ (DONE marker; EXPORT_FAILED on failure). The desktop builds tracker.onnx and scores each pair in the
# deploy sim (ops/node_score_loop.sh, NODE from agentic/scripts/node_addr.sh acp8); robot candidates: ops_g8/make_candidate.sh.
set -u
T=${T:-/mnt/filesystem-g4/tracks/acp}; NAME=${RUN_NAME:?}; RUN=$T/runs/$NAME; EVERY=${EXPORT_EVERY:-250}
: "${ACP_CODE:?frozen code}"; : "${ACP_FLAGS_FILE:?run flags file}"
while true; do
  for CK in $(ls "$RUN"/ckpt_*.pt 2>/dev/null | sort); do
    IT=$((10#$(basename "$CK" .pt | cut -d_ -f2))); [ $((IT % EVERY)) -ne 0 ] && continue
    D=$T/eval/pair_${NAME}_$(printf %06d "$IT"); { [ -f "$D/DONE" ] || [ -f "$D/EXPORT_FAILED" ]; } && continue
    [ $(( $(date +%s) - $(stat -c %Y "$CK") )) -lt 60 ] && continue
    echo "$(date -u +%FT%TZ) export $IT" >> "$T/eval/export_$NAME.log"
    flock /opt/acp_home/export.lock timeout 3600 nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      HOME=/opt/acp_home ACP_CODE="$ACP_CODE" ACP_FLAGS_FILE="$ACP_FLAGS_FILE" bash "$ACP_CODE/ops/export_pair.sh" "$RUN" "$IT" >> "$T/eval/export_$NAME.log" 2>&1 \
      && touch "$D/DONE" || { mkdir -p "$D"; echo "export failed rc $?" > "$D/EXPORT_FAILED"; }
  done
  sleep 300
done
