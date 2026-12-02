#!/usr/bin/env bash
# Per-checkpoint deploy-sim scoring of the next1 run (desktop, 2026-11-30 late; next-run plan item 6). Perfect maps, strike perturbation
# on, one deploy sim at a time (the shared flock). For one exported pair:
#   beams   10 square-on solid 4x4s, 3 fixed walks (desk_score_export.sh unchanged: grades, face hits, approach score)
#   stairs  stairs2, 2 walks (desk_score_stairs.sh; stairs_metrics.py now with the DESCENT section: heel gap, rear-foot support, nosing)
#   angled  the same 10 4x4s met 20 deg off square (BRIDGE_SPAWN yaw 20, as the s4x4 regression check), 2 walks, graded as beams;
#           walk 1 runs with the node's black box -> models/acp/next1/map_use.py (planner landings with the obstacle erased)
#   blocks  scene blocks12: 12 short solid 4x4 blocks (1 ft / 2 ft, yaw 0 / 20 / 45), 1 walk -> models/acp/next1/blocks_metrics.py
#   flat    flat scene, pad models/acp/next1/flat_check.txt: 10 m walk at vx 0.5, turn in place +-0.8 rad/s 8 s each, walking turn
#           -> models/acp/next1/flat_metrics.py (speed, turn rate, drift, torso tilt); 3 walks since 2026-11-30 late (flat/walk1-3,
#           models/acp/next1/flat_agg.py: means + spread; user-approved recommendation, one walk swung too much between checkpoints)
# then models/acp/next1/next1_summary.py (row in <run>/next1_scores.jsonl, md, TensorBoard deploy_next1/).
#   bash desk_score_next1.sh <pair dir> <out dir> <iteration> <run dir or -> [label]
set -u
SP=${SYS_PY:-$HOME/miniconda3/bin/python3}; PY=${SIM_PY:-$HOME/Projects/gwbc-x2/.venv/bin/python}
P=$1; O=$2; IT=$3; RUN=$4; LABEL=${5:-}
W=$(cd "$(dirname "$0")/../../../.." && pwd); SRC=$W/models/acp/code; N1=$W/models/acp/next1
B=$W/models/acp/sim_drive_beams10_20261130
mkdir -p "$O"; cd "$W"
[ -f "$O/beams/summary.json" ] || bash "$SRC/ops/desk_score_export.sh" "$P" "$O/beams" "$IT" - "$LABEL" > "$O/beams.log" 2>&1
[ -f "$O/stairs/stairs_summary.json" ] || bash "$SRC/ops/desk_score_stairs.sh" "$P" "$O/stairs" "$IT" - "$LABEL" > "$O/stairs.log" 2>&1
sim() {   # out scene pad spawn seed extra-node-args
  local o=$1 scene=$2 pad=$3 spawn=$4 seed=$5 extra=${6:-}
  mkdir -p "$o"
  exec 9> "${SIM_LOCK:-$HOME/acp_local_runs/.deploy_sim.lock}"; flock 9
  while docker ps --format '{{.Names}}' | grep -q x2hiking; do sleep 30; done
  SIM_RECORD=$o ACP_TRUTH=1 ACP_NODE_ARGS="--assist-on-start --truth-scans $extra" SIM_STRIKE_PERT=1 SIM_STRIKE_SEED=$seed \
    BRIDGE_SPAWN=$spawn ACP_DIR=$P WEB_VIEW_CAM=side timeout 600 deploy/hiking/sim/run_sim.sh --policy acp --scene $scene --pad script:$pad > "$o/run.log" 2>&1
  sleep 3; L=deploy/hiking/logs/$(ls -t deploy/hiking/logs | grep ^2026 | head -1); grep -a "strike\|HELD" "$L/bridge.log" > "$o/strikes.txt"
  deploy/hiking/sim/run_sim.sh --stop > /dev/null 2>&1
  flock -u 9; exec 9>&-
}
AS=("-0.5,-2.5,20" "-1.0,-2.8,20"); XB=$W/deploy/hiking/sim/scenes/beams10/scene.xml
for i in 0 1; do
  o=$O/angled/walk$((i + 1)); [ -f "$o/grades.json" ] && continue
  ex=""; [ $i = 0 ] && { mkdir -p "$o/bb"; ex="--blackbox $o/bb"; }
  sim "$o" beams10 deploy/hiking/sim/pad_scripts/beams10_up_walk.txt ${AS[$i]} $((11 + i)) "$ex"
  (cd "$B" && $PY plot_approach.py "$XB" "$o" "$o/approach.png" "$LABEL $IT angled 20 deg walk $((i + 1))" > "$o/plot.log" 2>&1 && $SP approach_metrics.py "$o" > "$o/metrics.txt" 2>&1) \
    || echo "angled walk $((i + 1)): plot / metrics failed" >> "$O/errors.txt"
  [ -f "$o/approach_metrics.json" ] && $SP -c "import json, sys; sys.path.insert(0, sys.argv[1]); import grade4x4 as G; \
json.dump({str(b): g for b, g in G.grade_dir(sys.argv[2])}, open(sys.argv[2] + '/grades.json', 'w'))" "$W/models/acp" "$o"
  [ $i -gt 0 ] && rm -f "$o/approach.png"
done
[ -f "$O/angled/map_use.json" ] || $SP "$N1/map_use.py" "$O/angled/walk1/bb" "$P" "$O/angled/map_use.json" > "$O/angled/map_use.txt" 2>&1 \
  || echo "map_use failed" >> "$O/errors.txt"
o=$O/blocks                                                   # short 4x4 blocks (1 ft / 2 ft, 0 / 20 / 45 deg), 1 walk
if [ ! -f "$o/blocks_metrics.json" ]; then
  sim "$o" blocks12 deploy/hiking/sim/pad_scripts/beams10_up_walk.txt "0,0,0" 11
  $PY "$N1/blocks_metrics.py" "$W/deploy/hiking/sim/scenes/blocks12/scene.xml" "$o" > "$o/metrics.txt" 2>&1 || echo "blocks metrics failed" >> "$O/errors.txt"
fi
o=$O/flat                                                     # flat walk + turns: 3 walks (spawn yaw 0 / +10 / -10 deg, seeds 11-13)
if [ ! -f "$o/flat_metrics.json" ]; then                      # -> flat_agg.py: means under the old keys + _sd / _min / _max / _walks
  FS=("0,0,0" "0,0,10" "0,0,-10")
  for i in 1 2 3; do
    ow=$o/walk$i; [ -s "$ow/flat_metrics.json" ] && continue
    sim "$ow" flat "$N1/flat_check.txt" "${FS[$((i - 1))]}" $((10 + i))
    $PY "$N1/flat_metrics.py" "$ow" "$W/deploy/hiking/sim/scenes/flat/scene.xml" > "$ow/flat_metrics.json" 2> "$ow/flat_metrics.err" \
      || { rm -f "$ow/flat_metrics.json"; echo "flat walk $i metrics failed" >> "$O/errors.txt"; }
  done
  $SP "$N1/flat_agg.py" "$o" > "$o/flat_agg.txt" 2>&1 || echo "flat aggregate failed" >> "$O/errors.txt"
fi
$SP "$N1/next1_summary.py" "$O" "$IT" "$RUN" "$LABEL"
