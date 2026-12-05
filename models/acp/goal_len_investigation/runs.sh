#!/usr/bin/env bash
cd /home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
D=$PWD/models/acp/goal_len_investigation
for spec in "beams10 1.0 beams10_up_walk.txt" "beams10 0.9 beams10_up_walk.txt" "flat 1.0 flat_20s.txt" "flat 0.9 flat_20s.txt"; do
  set -- $spec; sc=$1; g=$2; pad=$3; out=$D/${sc}_g$g; mkdir -p $out/bb
  deploy/hiking/sim/run_sim.sh --stop >/dev/null 2>&1
  SIM_RECORD=$out ACP_TRUTH=1 ACP_NODE_ARGS="--assist-on-start --truth-scans --goal-len $g --blackbox $out/bb" SIM_STRIKE_PERT=0 \
    ACP_DIR=$HOME/acp_robot_candidates/release_s3v2_023000 deploy/hiking/sim/run_sim.sh --policy acp --scene $sc --pad script:deploy/hiking/sim/pad_scripts/$pad > $out/run.log 2>&1
  sleep 3; L=deploy/hiking/logs/$(ls -t deploy/hiking/logs | grep ^2026 | head -1); cp $L/pose.csv $out/ 2>/dev/null
  deploy/hiking/sim/run_sim.sh --stop >/dev/null 2>&1
  echo "done $sc $g $(ls $out/bb)"
done
echo ALL_DONE
