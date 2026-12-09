#!/usr/bin/env bash
# Switch the gamepad sim (unit nist-pad-sim) between the S4 and S5 bundles, one command (2026-12-07; user wants to drive both).
# Two sims at once are not possible without changing the sim stack: one docker container name (x2hiking), one ROS domain (73),
# one reset port (5691), run_sim.sh refuses a second stack, and the one gamepad would drive both.
#   bash pad_sim.sh S4|S5 [spawn]     spawn: nist_start (default), garage_wall_foot, garage_rails_foot, nist_4x4s, nist_ramps, ...
set -euo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
case "$1" in
  S4) B=$HOME/acp_deploy_bundles/student_S4_pair36000_20261207 ;;
  S5) B=$(ls -d $HOME/acp_deploy_bundles/student_S5_pair38500_* | tail -1) ;;
  *) echo "usage: $0 S4|S5 [spawn]"; exit 2 ;;
esac
SP=${2:-nist_start}; [ -d "$B/models/acp" ] || { echo "no bundle $B"; exit 1; }
cd $REPO
systemctl --user stop nist-pad-sim 2>/dev/null || true; bash deploy/hiking/sim/run_sim.sh --stop >/dev/null 2>&1 || true
systemctl --user reset-failed nist-pad-sim 2>/dev/null || true
systemd-run --user --unit nist-pad-sim -q -p MemoryMax=6G -p WorkingDirectory=$REPO --setenv=DISPLAY=:1 \
  --setenv=XAUTHORITY=/run/user/1000/gdm/Xauthority --setenv=BUNDLE=$B --setenv=BRIDGE_SPAWN=$SP bash deploy/hiking/sim/run_nist_practice.sh
echo "nist-pad-sim: $(basename $B), spawn $SP (log deploy/hiking/logs/latest)"
