#!/usr/bin/env bash
# Deploy-sim scoring of the NODE run's exports on the desktop (2026-11-30, coordinator: "score the node run's exports too"). Every 5 min:
# list <node eval>/pair_<RUN_NAME>_<it> (read-only ssh), pull each complete one (DONE marker, or actor.npz + planner_attn.onnx +
# adapter_card.json older than 10 min: the node's exporter of 2026-11-30 writes no DONE yet), build tracker.onnx locally (the last step
# of desk_export.sh), then the same 3-walk straight-4x4 scoring as s4x4 (desk_score_export.sh; the deploy sim is shared through its
# flock, so only one sim runs at a time). Results: <mirror>/scores/<it>, <mirror>/deploy_scores.jsonl, TensorBoard deploy/... in
# ~/acp_node_tb/deploy (served by acp-tb as node/deploy), PROGRESS_MD models/acp/all8_progress.md, plots PLOT_PREFIX
# models/acp/all8_progress. Also pulls the node run's metrics.jsonl (training plot). Addresses never in files:
#   NODE=<login@address> NODE_EVAL=<node eval dir> NODE_RUN=<node run dir> RUN_NAME=s3_all8 bash node_score_loop.sh
# LABELS: optional "it=label,it=label" (e.g. 23250=pre-restart code).
set -u
NODE=${NODE:-$(bash "$(dirname "$(readlink -f "$0")")/../../../../agentic/scripts/node_addr.sh" "${NODE_NAME:-acp8}" 2>/dev/null)}   # address: agentic/config/nodes.local.json (node_addr.sh)
SRC=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); W=$(cd "$SRC/../../.." && pwd)
RN=${RUN_NAME:-s3_all8}; M=${MIRROR:-$HOME/acp_local_runs/node_$RN}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$M/pairs" "$M/scores" "$HOME/acp_node_tb/deploy"; [ -e "$M/tb" ] || ln -s "$HOME/acp_node_tb/deploy" "$M/tb"
export PROGRESS_MD=$W/models/acp/all8_progress.md PLOT_PREFIX=$W/models/acp/all8_progress
label() { local l; l=$(echo ",${LABELS:-}," | grep -o ",$1=[^,]*" | cut -d= -f2-); echo "node $RN${l:+ ($l)}"; }
while true; do
  rsync -a -e "$SSH" "$NODE:$NODE_RUN/metrics.jsonl" "$M/metrics.jsonl" 2>/dev/null
  for d in $($SSH "$NODE" "cd $NODE_EVAL && for p in pair_${RN}_*; do [ -f \$p/DONE ] && echo \$p && continue; \
      [ -f \$p/actor.npz ] && [ -f \$p/planner_attn.onnx ] && [ -f \$p/adapter_card.json ] && \
      [ \$(( \$(date +%s) - \$(stat -c %Y \$p/adapter_card.json) )) -gt 600 ] && echo \$p; done" 2>/dev/null | sort); do
    IT=$((10#${d##*_})); O=$M/scores/$(printf %06d $IT); [ -f "$O/summary.json" ] && continue
    D=$M/pairs/$d
    if [ ! -f "$D/tracker.onnx" ]; then
      rsync -a -e "$SSH" --exclude 'pair_eval_*' "$NODE:$NODE_EVAL/$d/" "$D/" || continue
      (cd "$W" && PYTHONPATH=deploy/acp ${SYS_PY:-$HOME/miniconda3/bin/python3} models/acp_depth/export_tracker_onnx.py "$D/actor.npz" \
        "$D/tracker.onnx" > "$D/tracker_onnx.out" 2>&1) || { echo "$(date +%FT%T) tracker.onnx $IT failed" >> "$M/score.log"; continue; }
    fi
    echo "$(date +%FT%T) scoring $d" >> "$M/score.log"
    bash "$SRC/ops/desk_score_export.sh" "$D" "$O" "$IT" "$M" "$(label $IT)" >> "$M/score.log" 2>&1
    [ -f "$O/summary.json" ] && touch "$O/DONE"
  done
  sleep 300
done
