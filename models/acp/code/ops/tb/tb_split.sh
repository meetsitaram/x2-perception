#!/usr/bin/env bash
# ops/tb/tb_split.sh (2026-12-01): one TensorBoard run per trainer process. Each restart writes a new event file that repeats the steps
# from its checkpoint; in one run TensorBoard draws them as one line that doubles back. Sub-runs are named by the process start (UTC).
#   bash ops/tb/tb_split.sh RAW_DIR (rsync target of <run>/tb) TB_DIR (what TensorBoard reads)
R=$1; D=$2
for f in "$R"/events.out.tfevents.*; do
  [ -f "$f" ] || continue
  ts=$(basename "$f" | cut -d. -f4); name=$(date -u -d @"$ts" +start_%m%d_%H%MZ)
  mkdir -p "$D/$name"; ln -f "$f" "$D/$name/$(basename "$f")" 2>/dev/null || cp -f "$f" "$D/$name/"
done
