#!/usr/bin/env bash
# Hiking sim stack in the gr00t-x2sim docker image: gwbc-x2's MuJoCo bridge (the robot), our depth stand-in (the chest
# camera) and our deploy node, one container, host network, ROS_DOMAIN_ID 73 on loopback (cannot reach a real X2).
# The pad runs on the host and sends UDP to the deploy node.
#
#   deploy/hiking/sim/run_sim.sh [--policy hiking|acp] [--no-gantry] [--scene park|flat|<course>] [--depth sim|flat] [--no-viewer] [--pad gamepad|keyboard|none|script:FILE   (keyboard = keys in the launching terminal)]
#   deploy/hiking/sim/run_sim.sh --stop
#   The whole extended map (every section of terrain-park extended_v5, level PARK_LEVEL, default 4):
#     PA_TERRAIN_V4K=$HOME/Projects/terrain-park/terrains/extended_v5 deploy/hiking/sim/run_sim.sh --policy acp --scene park_all
#   SIM_MEM (default 20g): the containers' memory cap.
#
# Logs: deploy/hiking/logs/<time>/{bridge,depth,deploy,pad}.log. Paths: GWBC (~/Projects/gwbc-x2), TERRAIN_PARK
# (~/Projects/terrain-park), MODEL (deploy/hiking/models/x2-hiking-in-the-wild), PYDEPS (~/.cache/x2-hiking-pydeps:
# onnxruntime for the image's python 3.10). Pad: SONIC's layout (hiking_deploy/pad.py).
# --policy acp: ACP + the fine depth student instead (deploy/acp/PLAN.md): ACP_DIR (the hand-over folder), ACP_STUDENT
# (student.pt), its 80 x 45 sim camera (deploy/acp/sim/acp_depth_pub.py); CAM_PITCH / CAM_ROLL: the simulated camera's offset;
# Spectator cameras (2026-12-06): SIM_CAMS_FILE=<json> (default cams_nist.json for --scene park_all_nist) gives the viewer fixed
# cameras (mirror_view.py --cams) and the pad PAD_SIM_CAMS=1: L1 tap = next camera, R1 tap = previous, speed nudges on D-pad up/down.
# Practice at the official apparatus with the robot's bundle: deploy/hiking/sim/run_nist_practice.sh.
# ACP_NODE_ARGS: extra acp_deploy.node arguments (--assist-on-start: no start ritual in sim; the robot stands up and the policy starts at launch and after every reset). BRIDGE_SPAWN="x,y,yaw_deg": start there (bridge_run.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEP="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$DEP/../.." && pwd)"
GWBC="${GWBC:-$HOME/Projects/gwbc-x2}"   # still needed: its MuJoCo bridge (x2_mujoco_ros_bridge.py) runs in the gr00t-x2sim image
. "$REPO/config/x2p_paths.sh"            # X2P_ROBOT_DESC / X2P_PY: this repo's copies, else gwbc-x2's (env wins)
TP="${TERRAIN_PARK:-$HOME/Projects/terrain-park}"
MODEL="$(readlink -f "${MODEL:-$DEP/models/x2-hiking-in-the-wild}")"
PYDEPS="${PYDEPS:-$HOME/.cache/x2-hiking-pydeps}"
IMAGE="${IMAGE:-gr00t-x2sim:latest}"
NAME=x2hiking
ACP_DIR="${ACP_DIR:-$HOME/projects/x2-perception/release/ckpt/acp}"
ACP_STUDENT="$(readlink -f "${ACP_STUDENT:-$REPO/models/acp_depth/runs/fine_v3/student.pt}")"
SCENE=park; VIEWER=1; PAD=gamepad; DEPTH=sim; POLICY=hiking
# sim default (user, 2026-11-29): the robot stands up and the policy starts at launch and after every reset, so the pad can drive
# at once; ACP_NODE_ARGS= (set, empty) restores the damped start with the L1+L2+R1+R2 / Y ritual
export ACP_NODE_ARGS="${ACP_NODE_ARGS---assist-on-start}"
# sim realism defaults (user, 2026-11-29): solid 4x4 boxes (SIM_SOLID_BEAMS, make_scene.py; a scene built before 2026-11-29 has
# height-field 4x4s: move scenes/<name> aside to rebuild), the training's strike perturbation (SIM_STRIKE_PERT, SIM_STRIKE_P 0.4, SIM_STRIKE_RELEASE 1: let go when the foot slides / is pushed up the face,
# bridge_run.py) and the camera delay measured on the robot (SIM_DEPTH_LATENCY_MS 80; the student's own time comes on top)
# Our apparatus is drawn (and collides) as its CAD model with its real materials when a current export is there
# (models/acp_depth/runs/park_app: plywood, cedar rails, door, gantry); the eval's wall boxes in one stretched wood texture looked
# wrong (user, 2026-11-28: "apparatus texture is completely messed up"). APPARATUS_MODEL=eval PA_APPARATUS_DIR=... restores the boxes.
if [[ -z "${APPARATUS_MODEL:-}" && -f "$REPO/models/acp_depth/runs/park_app/sim/apparatus.xml" ]]; then
  export APPARATUS_MODEL=cad PA_APPARATUS_DIR="${PA_APPARATUS_DIR:-$REPO/models/acp_depth/runs/park_app}"
fi
export PA_APPARATUS_DIR="${PA_APPARATUS_DIR:-$TP/apparatus/ours}"
# the tiles come from terrain-park's newest set when it is there (extended_v5 = extended_v4k unchanged + the sections of 2026-11-26)
[[ -z "${PA_TERRAIN_V4K:-}" && -d "$TP/terrains/extended_v5" ]] && export PA_TERRAIN_V4K="$TP/terrains/extended_v5"

if [[ "${1:-}" == "--stop" ]]; then
  docker stop -t 3 "${NAME}_view" >/dev/null 2>&1 || true
  docker stop -t 3 "${NAME}_web" >/dev/null 2>&1 || true
  docker stop -t 3 "$NAME" >/dev/null 2>&1 && echo "stack stopped" || echo "stack not running"
  PIDF="$(dirname "${BASH_SOURCE[0]}")/../logs/pose_log.pid"
  [[ -f "$PIDF" ]] && { kill "$(cat "$PIDF")" 2>/dev/null || true; rm -f "$PIDF"; }
  PADF="$(dirname "${BASH_SOURCE[0]}")/../logs/pad.pid"       # a pad left running would fight the next one (SIGINT: pygame)
  if [[ -f "$PADF" ]]; then P=$(cat "$PADF"); kill -INT "$P" 2>/dev/null && echo "pad stopped"; sleep 1; kill -9 "$P" 2>/dev/null; rm -f "$PADF"; fi
  exit 0
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene) SCENE="$2"; shift 2 ;;
    --policy) POLICY="$2"; shift 2 ;;
    --gantry) # the robot hangs from a soft gantry band, limp and crouched, feet on the floor; the band drops 3 s after the
              # deploy node's policy starts (it asks bridge_run), as one lowers a gantry once the controller holds the robot
              # (the bridge's pull point is z = 1.0 + band-length: -0.32 puts it just above standing height)
              GANTRY=1; shift ;;
    --no-gantry) GANTRY=0; shift ;;     # start standing with no support: only for a node started with --start wait (it publishes nothing until Y)
    --no-viewer) VIEWER=0; shift ;;
    --pad) PAD="$2"; shift 2 ;;
    --depth) DEPTH="$2"; shift 2 ;;     # sim = ray-cast the scene (the camera); flat = hiking_deploy/flat_depth.py (robot-side,
                                        # IMU + joints only: what a camera-less real robot would feed the policy)
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
# The gantry is the default (2026-11-26): both deploy nodes start limp ("damped start", as on the real robot), so a robot that is
# not hung up drops to the floor at once and the start sequence cannot lift it (it cost the user three launches that day).
if [[ "${GANTRY:-1}" == 1 && -z "${BRIDGE_START:-}" ]]; then
  export BRIDGE_START="--init-pose gantry-hang --band-length -0.32 --band-kp-mult 0.3 --band-release-after-s -1"
fi
NEED=("$MODEL/adapter_card.json"); [[ "$POLICY" == acp ]] && NEED=("$ACP_DIR/actor.npz" "$ACP_DIR/planner_attn.onnx" "$ACP_STUDENT")
[[ "$POLICY" == acp && "$DEPTH" != sim ]] && { echo "--policy acp needs --depth sim" >&2; exit 2; }
for p in "$GWBC/gear_sonic_deploy/scripts/x2_mujoco_ros_bridge.py" "${NEED[@]}" "$TP/apparatus/ours/eval/route.json" "$PYDEPS/onnxruntime"; do
  [[ -e "$p" ]] || { echo "missing: $p (see deploy/hiking/STATUS.md)" >&2; exit 1; }
done
docker ps -q --filter "name=^${NAME}(_view|_web)?$" | grep -q . && { echo "stack already running ($0 --stop first)" >&2; exit 1; }

RD="$X2P_ROBOT_DESC"
# a rebuilt scene waiting in scenes/<scene>.next goes in now, at this start, never under a running sim (the check above refuses those)
if [[ -f "$HERE/scenes/$SCENE.next/scene.xml" ]]; then
  mv "$HERE/scenes/$SCENE" "$HERE/scenes/${SCENE}_prev_$(date +%Y%m%d_%H%M%S)" 2>/dev/null; mv "$HERE/scenes/$SCENE.next" "$HERE/scenes/$SCENE" \
    && sed -i "s#scenes/$SCENE\.next/#scenes/$SCENE/#g" "$HERE/scenes/$SCENE/scene.xml" \
    && echo "      scene $SCENE: swapped in the rebuilt one (scenes/$SCENE.next; its asset paths rewritten to scenes/$SCENE)"
fi
S="$DEP/logs/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$S"
SC="$HERE/scenes/$SCENE"
# sim realism (config/sim_realism.yaml; user 2026-11-30 "make it a hard requirement"): this run's settings must equal the config's;
# deviate only with SIM_REALISM_OVERRIDE="key=value,..." (printed in red, recorded in $S/realism.txt with the config's sha256)
python3 "$REPO/config/sim_realism.py" check deploy_sim deploy_sim_enabled=$([ "${SIM_STRIKE_PERT:-1}" = 1 ] && echo true || echo false) \
  deploy_sim_p="${SIM_STRIKE_P:-0.4}" deploy_sim_release=$([ "${SIM_STRIKE_RELEASE:-1}" = 1 ] && echo true || echo false) deploy_sim_depth_latency_ms="${SIM_DEPTH_LATENCY_MS:-80}" \
  solid_beams=$([ "${SIM_SOLID_BEAMS:-1}" = 1 ] && echo true || echo false) --record "$S/realism.txt" || exit 3
# HARD refusal (user 2026-11-30: "How did the deploy sim go past that hard requirement check??" - it only printed a note for scenes
# built before the gate). The exact scene.xml about to be loaded is audited on EVERY launch (no trust in an old record): any
# height-field step outside a solid box, a source object without collision geometry (objects.json) or a lost tilt refuses the run (exit 3). Only SIM_REALISM_OVERRIDE="solid_obstacles=off" lets it through, printed in red.
if [[ -f "$SC/scene.xml" ]]; then
  "${PAD_PYTHON:-$X2P_PY}" "$REPO/config/sim_realism.py" scene "$SC/scene.xml" --record "$S/realism.txt" || {   # needs mujoco (system python3 has none: refused every scoring run 2026-11-30)
    echo -e "\e[31mREFUSED: scene $SCENE has obstacles that are not solid (see $S/realism.txt). Rebuild it with make_scene.py.\e[0m" >&2; exit 3; }
fi
# NIST canonical (user, 2026-12-06: "make sure the training, eval, sim setup all use the same one"): a scene with the official
# apparatus must carry NIST r3 (tile apparatus:ours_v4 with the r3 md5 stamp); ours_v2 / ours_v3 scenes are refused (exit 3) unless
# NIST_NONCANONICAL_REASON names why (eval/nist_canonical.py)
if [[ -f "$SC/scene.json" ]]; then
  python3 "$REPO/eval/nist_canonical.py" "$SC" > "$S/nist_canonical.txt" 2>&1 || {
    cat "$S/nist_canonical.txt" >&2
    echo -e "\e[31mREFUSED: scene $SCENE holds an old NIST apparatus build. Rebuild it (make_scene.py, default apparatus:ours_v4 = NIST r3).\e[0m" >&2; exit 3; }
fi
DOCK=(docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME:$HOME" -w "$DEP"
      -e PA_ROBOT_DIR="$RD" -e PA_APPARATUS_DIR="$PA_APPARATUS_DIR" -e PA_TERRAIN_DIR="$TP/terrains/extended_v1" -e APPARATUS_MODEL -e PA_TERRAIN_V4K -e PARK_LEVEL -e PARK_LOOSE -e SIM_SOLID_BEAMS --memory "${SIM_MEM:-20g}")
if [[ ! -f "$SC/scene.xml" ]]; then
  echo "[1/3] building scene '$SCENE' ..."
  "${DOCK[@]}" "$IMAGE" python3 "$HERE/make_scene.py" --scene "$SCENE" --out "$SC" > "$S/scene.log" 2>&1 \
    || { tail -20 "$S/scene.log"; exit 1; }
  tail -1 "$S/scene.log"
else
  echo "[1/3] scene '$SCENE' (cached: $SC; delete it to rebuild)"
fi

FLAT="$HERE/scenes/flat"
if [[ "$DEPTH" == flat && ! -f "$FLAT/scene.xml" ]]; then
  echo "      building the flat scene for --depth flat ..."
  "${DOCK[@]}" "$IMAGE" python3 "$HERE/make_scene.py" --scene flat --out "$FLAT" > "$S/scene_flat.log" 2>&1 || { tail -20 "$S/scene_flat.log"; exit 1; }
fi
[[ -z "${SIM_CAMS_FILE:-}" && "$SCENE" == park_all_nist ]] && SIM_CAMS_FILE="$HERE/cams_nist.json"
if [[ -n "${SIM_CAMS_FILE:-}" ]]; then export SIM_CAMS_FILE PAD_SIM_CAMS=1; fi   # sim pad only (pad.py on the robot never gets it)
VIEW=0; X11=()
if (( VIEWER )) && [[ -n "${DISPLAY:-}" ]]; then
  VIEW=1      # our mirror viewer (own process); the bridge's in-loop viewer halves the sim speed on the park
  X11=(-e DISPLAY -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
  [[ -n "${XAUTHORITY:-}" ]] && X11+=(-e XAUTHORITY -v "$XAUTHORITY:$XAUTHORITY:ro")
fi
# BRIDGE_SPAWN may be a spawn name of the scene (scene.json 'spawns', e.g. garage_wall_foot: the captured stairs, 2026-12-05)
if [[ -n "${BRIDGE_SPAWN:-}" && ! "$BRIDGE_SPAWN" =~ ^[-0-9.]+, ]]; then
  BRIDGE_SPAWN=$(python3 -c "import json,sys;s=[p for p in json.load(open(sys.argv[1])).get('spawns',[]) if p['name']==sys.argv[2]];print('%g,%g,%g'%(s[0]['x'],s[0]['y'],s[0]['yaw_deg']) if s else '')" "$SC/scene.json" "$BRIDGE_SPAWN")
  [[ -z "$BRIDGE_SPAWN" ]] && { echo "unknown spawn name (scene.json spawns of $SCENE)" >&2; exit 2; }
  export BRIDGE_SPAWN; echo "      spawn $BRIDGE_SPAWN"
fi
echo "[2/3] container: bridge + depth + deploy (logs $S)"
ROSENV=(-e ROS_DOMAIN_ID=73 -e ROS_LOCALHOST_ONLY=1 -e ROS_LOG_DIR="$S/ros" -e PYTHONUNBUFFERED=1 -e PYTHONPATH="$DEP:$REPO/deploy/acp:$PYDEPS")
# each process logs its exit code to exits.log (on 2026-11-15 a viewer crash took the whole stack down twice, unexplained)
# GPU for the ACP sim camera (2026-12-05): SIM_DEPTH_GPU=1 (default) renders the waist depth with OpenGL on the GPU, as the student
# was trained (< 7 ms a frame; the CPU ray cast took 50-115 ms with the robot's legs in view, 8-16 Hz). SIM_DEPTH_GPU=0 = CPU ray cast.
GPUARGS=(); [[ "${SIM_DEPTH_GPU:-1}" == 1 ]] && GPUARGS=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all)
"${DOCK[@]}" -d --name "$NAME" --network host --ipc shareable "${GPUARGS[@]}" -e SIM_DEPTH_GPU="${SIM_DEPTH_GPU:-1}" "${ROSENV[@]}" -e HIKING_DEBUG -e BRIDGE_IMU -e BRIDGE_START -e BRIDGE_SPAWN -e ACP_NODE_ARGS -e ACP_TRUTH -e ACP_RELAY -e SIM_STRIKE_PERT -e SIM_STRIKE_P -e SIM_STRIKE_RELEASE -e SIM_STRIKE_SEED -e SIM_DEPTH_LATENCY_MS -e SIM_RECORD -e DEPTH="$DEPTH" \
  -e POLICY="$POLICY" -e ACP_DIR="$ACP_DIR" -e ACP_STUDENT="$ACP_STUDENT" -e CAM_PITCH="${CAM_PITCH:-0}" -e CAM_ROLL="${CAM_ROLL:-0}" "$IMAGE" bash -c '
    source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
    S="$1"; shift; SC="$1"; shift; MODEL="$1"; shift; GWBC="$1"; shift; RD="$1"; shift
    run() { local n="$1"; shift; "$@" > "$S/$n.log" 2>&1; echo "$(date +%T) $n exited $?" >> "$S/exits.log"; }
    run bridge python3 "'"$HERE"'/bridge_run.py" "$GWBC/gear_sonic_deploy/scripts/x2_mujoco_ros_bridge.py" --mjcf "$SC/scene.xml" \
      --imu-from ${BRIDGE_IMU:-torso} ${BRIDGE_START:---init-pose stand_settled --no-elastic-band} --no-scene-zmq --no-hand-zmq &
    sleep 4
    if [[ "$POLICY" == acp ]]; then
      DEPTH_ENV=(); [[ "$SIM_DEPTH_GPU" == 1 ]] && DEPTH_ENV=(env MUJOCO_GL=egl)    # EGL for the depth process only
      run depth "${DEPTH_ENV[@]}" python3 "'"$REPO"'/deploy/acp/sim/acp_depth_pub.py" --scene "$SC/scene.xml" --cam-pitch "$CAM_PITCH" --cam-roll "$CAM_ROLL" --latency-ms "${SIM_DEPTH_LATENCY_MS:-80}" ${ACP_TRUTH:+--truth-scans} &
      if [[ -n "$ACP_RELAY" ]]; then   # the C++ command relay (deploy/acp/robot/cmd_relay, built in ws_sim) writes the bus
        run relay "'"$REPO"'/deploy/acp/robot/cmd_relay/ws_sim/install/x2p_cmd_relay/lib/x2p_cmd_relay/x2p_cmd_relay" &
        RELAY_ARGS="--relay-prefix /x2p/relay"
      fi
      run deploy python3 -m acp_deploy.node --acp "$ACP_DIR" --student "$ACP_STUDENT" --sim-reset-port 5691 ${HIKING_DEBUG:+--debug} $RELAY_ARGS $ACP_NODE_ARGS &
    else
      if [[ "$DEPTH" == flat ]]; then run depth python3 -m hiking_deploy.flat_depth --mjcf "'"$FLAT"'/scene.xml" --model "$MODEL" &
      else run depth python3 "'"$HERE"'/depth_pub.py" --scene "$SC/scene.xml" --model "$MODEL" & fi
      run deploy python3 -m hiking_deploy.node --model "$MODEL" --sim-reset-port 5691 ${HIKING_DEBUG:+--debug} --limits-mjcf "$RD/mjcf/x2_ultra.xml" &
    fi
    trap "echo \"\$(date +%T) container got TERM/INT\" >> \"$S/exits.log\"; kill 0" TERM INT; wait' _ "$S" "$SC" "$MODEL" "$GWBC" "$RD" > "$S/container.id"
if (( VIEW )); then   # the viewer in a container of its own: its crash can never stop the robot; it reopens after a crash
  "${DOCK[@]}" -d --name "${NAME}_view" --network host --ipc "container:$NAME" --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e WEB_VIEW_CAM -e SIM_CAMS_FILE \
    "${ROSENV[@]}" "${X11[@]}" -w "$HERE" "$IMAGE" bash -c '
      source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
      until python3 mirror_view.py --scene "$2/scene.xml" >> "$1/viewer.log" 2>&1; do
        echo "$(date +%T) viewer crashed ($?), reopening" >> "$1/exits.log"; sleep 2; done' _ "$S" "$SC" > /dev/null
fi
# the same picture for a web page (web_view.py: off-screen render on the GPU, motion JPEG on http://localhost:8768/stream;
# deploy/hiking/sim/spawn_page.py shows it beside the map). WEB_VIEW=0 leaves it out.
if [[ "${WEB_VIEW:-1}" == 1 ]]; then
  "${DOCK[@]}" -d --name "${NAME}_web" --network host --ipc "container:$NAME" --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e MUJOCO_GL=egl -e WEB_VIEW_CAM "${ROSENV[@]}" -w "$HERE" "$IMAGE" bash -c '
      source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
      until python3 web_view.py --scene "$2/scene.xml" >> "$1/web_view.log" 2>&1; do
        echo "$(date +%T) web view crashed ($?), restarting" >> "$1/exits.log"; sleep 2; done' _ "$S" "$SC" > /dev/null
fi
sleep 8
for f in bridge depth deploy; do
  [[ -f "$S/$f.log" ]] && printf '  %-7s %s\n' "$f" "$(grep -v '^\s*$' "$S/$f.log" | tail -1 | cut -c1-150)"
done
docker ps -q --filter "name=^${NAME}$" | grep -q . || { echo "container exited; see $S/*.log" >&2; exit 1; }
ln -sfn "$S" "$DEP/logs/latest"

PY="${PAD_PYTHON:-$X2P_PY}"
"$PY" "$HERE/pose_log.py" --out "$S/pose.csv" > "$S/pose_log.log" 2>&1 &   # ground-truth pelvis pose (sim only); --stop ends it
echo $! > "$DEP/logs/pose_log.pid"
case "$PAD" in
  none) echo "[3/3] no pad. Run: $PY $DEP/hiking_deploy/pad.py --source gamepad|keyboard" ;;
  script:*) echo "[3/3] scripted pad: ${PAD#script:}"; [[ -f "$DEP/logs/pad.pid" ]] && kill -0 "$(cat "$DEP/logs/pad.pid")" 2>/dev/null \
       && { echo "another pad is running (pid $(cat "$DEP/logs/pad.pid")); $0 --stop first" >&2; exit 1; }
     "$PY" "$DEP/hiking_deploy/pad.py" --source script --script "${PAD#script:}" > "$S/pad.log" 2>&1
     sleep 1; "$PY" "$HERE/pose_log.py" --summary "$S/pose.csv" "$S/deploy.log" | tee "$S/summary.txt" ;;
  keyboard|terminal) echo "[3/3] keys in this terminal (q quits the pad; $0 --stop ends the sim)."
     "$PY" "$DEP/hiking_deploy/pad.py" --source terminal ;;
  *) echo "[3/3] gamepad (SONIC layout): hold L1+L2+R1+R2 3 s, then Y = stand; hold L2 + left stick = walk (up) / turn (sideways); right stick = camera;"
     [[ -n "${PAD_SIM_CAMS:-}" ]] && echo "      spectator cameras ($SIM_CAMS_FILE): L1 tap = next, R1 tap = previous (R1 held = orbit); speed -/+ on D-pad down/up"
     echo "      L1/R1 speed -/+; e-stop A+X + pump both triggers; View/Back 1 s = reset. Ctrl-C quits the pad; $0 --stop ends the sim."
     ( "$PY" "$DEP/hiking_deploy/pad.py" --source "$PAD" & echo $! > "$DEP/logs/pad.pid"; wait ) 2>&1 | tee "$S/pad.log" ;;
esac
