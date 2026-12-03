#!/usr/bin/env bash
# Deploy-sim scoring of one exported pair on the 10 straight solid 4x4s (desktop; 2026-11-30, straight-4x4 run). Three walks, FIXED
# at every export so the numbers compare over time: pelvis 0.96 / 1.96 / 3.06 m before the first face (BRIDGE_SPAWN x = 0 / -1.0 /
# -2.1), strike-perturbation seeds 11 / 12 / 13; stick forward (pad script beams10_up_walk.txt), perfect maps (ACP_TRUTH=1
# --truth-scans), strike perturbation on (p 0.4). Per walk: approach_replay + approach_metrics.json + grades (models/acp/grade4x4.py)
# + strikes / holds from the bridge log; walk 1 also gets the chart (approach.png) with the two reference crossings in its top row.
# Then approach_score over the three walks and models/acp/score_summary.py (summary.json, progress md, TensorBoard deploy/, plots).
#   bash desk_score_export.sh <pair dir> <out dir> <iteration> <run dir or -> [label]
# Waits for the deploy-sim lock (flock, SIM_LOCK) and while another deploy-sim container (x2hiking*) runs. Uses the GPU only for the sim's own renderer (small).
set -u
SP=${SYS_PY:-$HOME/miniconda3/bin/python3}
P=$1; O=$2; IT=$3; RUN=$4; LABEL=${5:-}
W=$(cd "$(dirname "$0")/../../../.." && pwd)                 # repo root
B=$W/models/acp/sim_drive_beams10_20261130; PY=${SIM_PY:-$HOME/Projects/gwbc-x2/.venv/bin/python}
XML=$W/deploy/hiking/sim/scenes/beams10/scene.xml
REF_G="$B/goal_len/g0.9:7:g0.9 beam 7 (GOOD)"; REF_B="$B/pairs/s3_v6z4:3:s3_v6z4 35,500 beam 3 (BAD)"
mkdir -p "$O"; cd "$W"
SPAWNS=("0,0,0" "-1.0,0,0" "-2.1,0,0"); SEEDS=(11 12 13)
for i in 0 1 2; do
  o=$O/walk$((i + 1)); [ -f "$o/approach_metrics.json" ] && continue
  mkdir -p "$o"
  # one deploy sim at a time across scorers (s4x4 and the node-export scorer, 2026-11-30): the whole walk holds $SIM_LOCK
  exec 9> "${SIM_LOCK:-$HOME/acp_local_runs/.deploy_sim.lock}"; flock 9
  while docker ps --format '{{.Names}}' | grep -q x2hiking; do sleep 30; done
  SIM_RECORD=$o ACP_TRUTH=1 ACP_NODE_ARGS="--assist-on-start --truth-scans" SIM_STRIKE_PERT=1 SIM_STRIKE_SEED=${SEEDS[$i]} \
    BRIDGE_SPAWN=${SPAWNS[$i]} ACP_DIR=$P WEB_VIEW_CAM=side \
    timeout 600 deploy/hiking/sim/run_sim.sh --policy acp --scene beams10 --pad script:deploy/hiking/sim/pad_scripts/beams10_up_walk.txt > "$o/run.log" 2>&1
  sleep 3; L=deploy/hiking/logs/$(ls -t deploy/hiking/logs | grep ^2026 | head -1); grep -a "strike\|HELD" "$L/bridge.log" > "$o/strikes.txt"
  deploy/hiking/sim/run_sim.sh --stop > /dev/null 2>&1
  flock -u 9; exec 9>&-
  (cd "$B" && $PY plot_approach.py "$XML" "$o" "$o/approach.png" "x" > "$o/plot.log" 2>&1 && $SP approach_metrics.py "$o" > "$o/metrics.txt" 2>&1) \
    || echo "walk $((i + 1)): plot / metrics failed (see $o/plot.log)" >> "$O/errors.txt"
  [ -f "$o/approach_metrics.json" ] && $SP -c "import json, sys; sys.path.insert(0, sys.argv[1]); import grade4x4 as G; \
json.dump({str(b): g for b, g in G.grade_dir(sys.argv[2])}, open(sys.argv[2] + '/grades.json', 'w'))" "$W/models/acp" "$o"
  [ $i -gt 0 ] && rm -f "$o/approach.png"                    # the chart for walk 1 only
done
o=$O/walk1                                                    # walk 1's chart: grades in the titles, reference crossings on top
[ -f "$o/approach_metrics.json" ] && (cd "$B" && GRADES=$o/grades.json REF_PANELS="$REF_G;$REF_B" $PY plot_approach.py "$XML" "$o" "$o/approach.png" \
  "$LABEL iteration $IT, walk 1 (pelvis 0.96 m before the first face), deploy sim, perfect maps, strike perturbation on" > "$o/plot2.log" 2>&1)
(cd "$W/models/acp" && APPROACH_OUT=$O/approach_score.json $PY approach_score.py "$O/walk1" "$O/walk2" "$O/walk3" > "$O/approach_score.txt" 2>&1)
$SP "$W/models/acp/score_summary.py" "$O" "$IT" "$RUN" "$LABEL"
