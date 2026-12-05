#!/usr/bin/env bash
# Stairs-course scoring of the node run's exports (2026-11-30): every 5 min, each pair that node_score_loop.sh pulled and scored on the
# 4x4s (<mirror>/scores/<it>/summary.json) and that has no stairs score yet gets desk_score_stairs.sh -> <mirror>/stairs/<it>,
# models/acp/all8_stairs.md, <mirror>/stairs_scores.jsonl, TensorBoard deploy_stairs/... in ~/acp_node_tb/deploy, plot
# models/acp/all8_progress_stairs.png (release baseline: models/acp/stairs/baseline_release). Shares the deploy-sim flock.
#   RUN_NAME=s3_all8 LABELS="23250=pre-restart code" bash node_stairs_loop.sh
set -u
NODE=${NODE:-$(bash "$(dirname "$(readlink -f "$0")")/../../../../agentic/scripts/node_addr.sh" "${NODE_NAME:-acp8}" 2>/dev/null)}   # address: agentic/config/nodes.local.json (node_addr.sh)
SRC=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); W=$(cd "$SRC/../../.." && pwd)
RN=${RUN_NAME:-s3_all8}; M=${MIRROR:-$HOME/acp_local_runs/node_$RN}
export STAIRS_MD=$W/models/acp/all8_stairs.md PLOT_PREFIX=$W/models/acp/all8_progress
label() { local l; l=$(echo ",${LABELS:-}," | grep -o ",$1=[^,]*" | cut -d= -f2-); echo "node $RN${l:+ ($l)}"; }
while true; do
  for S in $(ls -d "$M"/scores/*/ 2>/dev/null | sort); do
    IT=$((10#$(basename "$S"))); [ -f "$S/summary.json" ] || continue
    O=$M/stairs/$(printf %06d $IT); [ -f "$O/stairs_summary.json" ] && continue
    D=$M/pairs/pair_${RN}_$(printf %06d $IT); [ -f "$D/tracker.onnx" ] || continue
    echo "$(date +%FT%T) stairs $IT" >> "$M/stairs.log"
    bash "$SRC/ops/desk_score_stairs.sh" "$D" "$O" "$IT" "$M" "$(label $IT)" >> "$M/stairs.log" 2>&1
  done
  sleep 300
done
