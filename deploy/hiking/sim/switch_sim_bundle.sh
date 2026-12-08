#!/bin/bash
# Switch the gamepad sim (unit nist-pad-sim) to a student bundle. Usage: bash switch_sim_bundle.sh S4|S5 [spawn]
#   spawn: nist_start (default), garage_wall_foot, garage_rails_foot
case "$1" in nist_challenge|"") B=$HOME/acp_deploy_bundles/nist_challenge;; S4) B=$HOME/acp_deploy_bundles/student_S4_pair36000_20261207;; S5) B=$HOME/acp_deploy_bundles/student_S5_pair38500_20261207;; *) B=$HOME/acp_deploy_bundles/$1; [ -d $B ] || { echo "S4, S5 or a folder name in ~/acp_deploy_bundles"; exit 1; };; esac
SP=${2:-nist_start}
cd /home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2 && timeout 60 bash deploy/hiking/sim/run_sim.sh --stop >/dev/null 2>&1
systemctl --user stop nist-pad-sim 2>/dev/null; systemctl --user reset-failed nist-pad-sim 2>/dev/null; docker stop x2hiking_web x2hiking >/dev/null 2>&1; docker rm x2hiking_web x2hiking >/dev/null 2>&1
for i in $(seq 30); do systemctl --user is-active -q nist-pad-sim || break; sleep 1; done; systemctl --user reset-failed nist-pad-sim 2>/dev/null
systemd-run --user --unit nist-pad-sim -p MemoryMax=6G --working-directory=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2 \
  -E DISPLAY=:1 -E XAUTHORITY=/run/user/1000/gdm/Xauthority -E BUNDLE=$B -E BRIDGE_SPAWN=$SP /usr/bin/bash deploy/hiking/sim/run_nist_practice.sh
echo "sim now: $1 at $SP"
