#!/bin/bash
# PC2: the waist depth camera on the robot's face screen (PC3) while our stack runs, as gear-sonic/interact/face_camera_feed.sh
# does for the head camera, but one long-running process pushing the newest frame as a 1 s still (no 3 s clips, no per-update
# ROS start): the screen lags by about one copy + play round trip. Ctrl-C / TERM restores the vendor idle face.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PC3="${X2_PC3_HOST:-$(cat ~/.x2_pc3_host)}"   # PC3 address: kept on PC2, out of the repo
DEST_DIR=/opt/x2_interact/media
CLIP_S="${CLIP_S:-0}"         # 0 = the newest frame as a 1 s still, refreshed as fast as copy + play allow
WORK=/tmp/x2p_face
. "$HERE/../../../config/x2p_paths.sh" 2>/dev/null || X2P_PY=/home/run/gear-sonic/venv/bin/python X2P_FACE=/home/run/gear-sonic/interact/x2_face.sh X2P_ROBOT_ENV=/home/run/gear-sonic/robot_env.env   # (fallback: the file not synced yet)
# X2P_PY, X2P_FACE: this repo's venv / face script, else SONIC's
PY=$X2P_PY
FACE=$X2P_FACE
export LD_LIBRARY_PATH=/opt/ros/humble/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages
mkdir -p "$WORK"
trap '"$FACE" off; exit 0' INT TERM
# Only the camera view coloured by height above the floor goes to the face screen (user, 2026-11-29).
"$PY" "$HERE/face_depth_capture.py" --loop --out "$WORK" --pc3 "$PC3"
"$FACE" off
