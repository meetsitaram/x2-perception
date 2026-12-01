#!/usr/bin/env bash
# Flat-walk A/B (2026-11-30, next1 23,250 walked 0.88 m/s with 14 deg torso lean vs release 0.61 / 6): the same flat_check walk for
# other pairs 250 iterations after release (node s3_all8 23,250, desktop s4x4 23,250). Output ~/acp_local_runs/next1/flat_ab/<name>.
set -u
W=$(cd "$(dirname "$0")/../../.." && pwd); N1=$W/models/acp/next1; PY=$HOME/Projects/gwbc-x2/.venv/bin/python
cd "$W"
for spec in "s3all8_23250:$HOME/acp_local_runs/node_s3_all8/pairs/pair_s3_all8_023250" "s4x4_23250:$HOME/acp_local_runs/s4x4/pairs/pair_023250"; do
  nm=${spec%%:*}; P=${spec#*:}; o=$HOME/acp_local_runs/next1/flat_ab/$nm; [ -f "$o/flat_metrics.json" ] && continue; mkdir -p "$o"
  exec 9> "$HOME/acp_local_runs/.deploy_sim.lock"; flock 9
  while docker ps --format '{{.Names}}' | grep -q x2hiking; do sleep 30; done
  SIM_RECORD=$o ACP_TRUTH=1 ACP_NODE_ARGS="--assist-on-start --truth-scans" SIM_STRIKE_PERT=1 SIM_STRIKE_SEED=11 BRIDGE_SPAWN=0,0,0 ACP_DIR=$P \
    WEB_VIEW_CAM=side timeout 600 deploy/hiking/sim/run_sim.sh --policy acp --scene flat --pad script:$N1/flat_check.txt > "$o/run.log" 2>&1
  sleep 3; deploy/hiking/sim/run_sim.sh --stop > /dev/null 2>&1
  flock -u 9; exec 9>&-
  $PY "$N1/flat_metrics.py" "$o" "$W/deploy/hiking/sim/scenes/flat/scene.xml" > "$o/flat_metrics.json" 2> "$o/err.txt"
done
touch $HOME/acp_local_runs/next1/flat_ab/DONE
