#!/usr/bin/env bash
# Stairs-course scoring of one exported pair in the deploy sim (desktop, 2026-11-30): scene stairs2 (two straight solid staircases,
# deploy/hiking/sim/make_scene.py STAIRS2), 2 fixed walks (BRIDGE_SPAWN x 0 / -1.0, strike-perturbation seeds 11 / 12), stick forward
# (pad script beams10_up_walk.txt), perfect maps, strike perturbation on. Per walk models/acp/stairs/stairs_metrics.py (json + true-scale
# chart; the chart is kept for walk 1), then models/acp/stairs/stairs_summary.py (md row, jsonl, TensorBoard deploy_stairs/, plot).
# The deploy sim is shared through the same flock as desk_score_export.sh (one sim at a time).
#   bash desk_score_stairs.sh <pair dir> <out dir> <iteration> <run dir or -> [label]
set -u
SP=${SYS_PY:-$HOME/miniconda3/bin/python3}
P=$1; O=$2; IT=$3; RUN=$4; LABEL=${5:-}
W=$(cd "$(dirname "$0")/../../../.." && pwd); PY=${SIM_PY:-$HOME/Projects/gwbc-x2/.venv/bin/python}
XML=$W/deploy/hiking/sim/scenes/stairs2/scene.xml
mkdir -p "$O"; cd "$W"
SPAWNS=("0,0,0" "-1.0,0,0"); SEEDS=(11 12)
for i in 0 1; do
  o=$O/walk$((i + 1)); [ -f "$o/stairs_metrics.json" ] && continue
  mkdir -p "$o"
  exec 9> "${SIM_LOCK:-$HOME/acp_local_runs/.deploy_sim.lock}"; flock 9
  while docker ps --format '{{.Names}}' | grep -q x2hiking; do sleep 30; done
  SIM_RECORD=$o ACP_TRUTH=1 ACP_NODE_ARGS="--assist-on-start --truth-scans" SIM_STRIKE_PERT=1 SIM_STRIKE_SEED=${SEEDS[$i]} \
    BRIDGE_SPAWN=${SPAWNS[$i]} ACP_DIR=$P WEB_VIEW_CAM=side \
    timeout 600 deploy/hiking/sim/run_sim.sh --policy acp --scene stairs2 --pad script:deploy/hiking/sim/pad_scripts/beams10_up_walk.txt > "$o/run.log" 2>&1
  sleep 3; deploy/hiking/sim/run_sim.sh --stop > /dev/null 2>&1
  flock -u 9; exec 9>&-
  $PY "$W/models/acp/stairs/stairs_metrics.py" "$XML" "$o" "$LABEL iteration $IT, stairs walk $((i + 1))" > "$o/metrics.txt" 2>&1 \
    || echo "walk $((i + 1)): stairs metrics failed (see $o/metrics.txt)" >> "$O/errors.txt"
  [ $i -gt 0 ] && rm -f "$o/stairs.png"
done
$SP "$W/models/acp/stairs/stairs_summary.py" "$O" "$IT" "$RUN" "$LABEL"
