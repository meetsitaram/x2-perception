#!/usr/bin/env bash
# Gamepad practice at the official (NIST) apparatus (user, 2026-12-06): the extended map park_all_nist (park_all with the official
# apparatus = NIST r3, eval course ours_v4: eval/nist_canonical.py, photo textures), the robot spawned at the apparatus start (spawn nist_start; others: nist_4x4s, nist_ramps,
# nist_flat, nist_stairs), the robot's bundle (depth student C_c_a + pair 32,500, waist camera, pitch -2.0, the robot's turn settings),
# GPU depth, spectator cameras from cams_nist.json (L1 tap = next, R1 tap = previous; camera 0 = chase).
#
#   deploy/hiking/sim/run_nist_practice.sh [spawn_name]        (foreground; the pad waits for a controller, its lines go to logs/latest/pad.log)
#   systemd-run --user --unit nist-pad-sim -p MemoryMax=2G --setenv=DISPLAY=$DISPLAY --setenv=XAUTHORITY=$XAUTHORITY \
#       bash deploy/hiking/sim/run_nist_practice.sh            (detached)
#   deploy/hiking/sim/run_sim.sh --stop                         (stops the sim and the pad)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="${BUNDLE:-$HOME/acp_deploy_bundles/student_C_c_a_20261203}"
export ACP_DIR="$B/models/acp" ACP_STUDENT="$B/models/student_waist.onnx" X2P_CAM_MOUNT=waist CAM_PITCH=-2.0 CAM_ROLL=0.0
export ACP_NODE_ARGS="--assist-on-start --cam-pitch -2.0 --cam-roll 0.0 --goal-len 1.0 --bearing-max 1.0 --turn-expo 2.0 --turn-dead 0.12"
export SIM_DEPTH_GPU=1 SIM_SOLID_BEAMS=1 SIM_STRIKE_PERT=1 SIM_DEPTH_LATENCY_MS=80
export PA_TERRAIN_V4K="${PA_TERRAIN_V4K:-$HOME/Projects/terrain-park/terrains/extended_v5}"
export BRIDGE_SPAWN="${1:-${BRIDGE_SPAWN:-nist_start}}" SIM_CAMS_FILE="${SIM_CAMS_FILE:-$HERE/cams_nist.json}"
export PAD_SIM_CAMS=1
# a rebuilt scene in scenes/park_all_nist.next is swapped in by run_sim.sh at this start
bash "$HERE/run_sim.sh" --policy acp --scene ${SCENE:-park_all_nist} --pad none
# the pad (sim only: L1 / R1 taps switch the viewer's camera): waits for a controller, restarts if it drops out, ends with the sim
DEP="$(cd "$HERE/.." && pwd)"; S="$(readlink -f "$DEP/logs/latest")"; REPO="$(cd "$DEP/../.." && pwd)"
. "$REPO/config/x2p_paths.sh"; PY="${PAD_PYTHON:-$X2P_PY}"
has_pad() { PYGAME_HIDE_SUPPORT_PROMPT=1 "$PY" -c "import pygame,sys;from pygame._sdl2 import controller as c;pygame.init();c.init();sys.exit(c.get_count()==0)" 2>/dev/null; }
echo "pad: waiting for a gamepad (log $S/pad.log)"; said=0
while docker ps -q --filter "name=^x2hiking$" | grep -q .; do
  if has_pad; then
    "$PY" "$DEP/hiking_deploy/pad.py" --source gamepad >> "$S/pad.log" 2>&1 & echo $! > "$DEP/logs/pad.pid"; wait $! || true; said=0
  elif (( ! said )); then echo "$(date +%T) no gamepad yet: turn it on / plug it in" >> "$S/pad.log"; said=1; fi
  sleep 3
done
echo "sim stopped; pad loop ends"
