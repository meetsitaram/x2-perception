#!/usr/bin/env bash
# Dry run of the motor health log on the desktop, isolated from any live sim (own container network, ROS on loopback):
# the real acp_deploy.node with the bundle's models against fake_bus.py, 3 runs of SECS s:
#   A health log on,  bus as the sim sends it (temperatures 0, no power board)  -> CSVs written with NaN, node alive
#   B --no-health-log, same bus                                                 -> the step-time baseline
#   C health log on,  bus with temperatures and the power board                 -> values, 10 s summary line
# Then health_check.py compares step p50 / p99 (A vs B) and checks the files.   usage: health_dry_run.sh OUT_DIR
set -euo pipefail
OUT="$(readlink -f "$1")"; mkdir -p "$OUT"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
B="${BUNDLE:-$HOME/acp_deploy_bundles/student_C_c_a_20261203}"
REC="${REC:-$HOME/acp_robot_logs/20261203_live_c_a/run_20261204_113259/joint_pos.csv}"
SECS="${SECS:-45}"
docker run --rm --name x2p_health_dry -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME:$HOME" -w "$REPO/deploy/hiking" --memory 8g --cpus 6 \
  -e ROS_DOMAIN_ID=74 -e ROS_LOCALHOST_ONLY=1 -e ROS_LOG_DIR="$OUT/ros" -e PYTHONUNBUFFERED=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e PYTHONPATH="$REPO/deploy/hiking:$REPO/deploy/acp:$HOME/.cache/x2-hiking-pydeps" "${IMAGE:-gr00t-x2sim:latest}" bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
  OUT="$1"; B="$2"; REC="$3"; SECS="$4"; T="$5"
  one() { local n="$1" mode="$2"; shift 2; mkdir -p "$OUT/$n"
    python3 "$T/fake_bus.py" --header "$REC" --mode "$mode" --seconds $((SECS + 6)) > "$OUT/$n/bus.log" 2>&1 &
    timeout -s INT "$SECS" python3 -m acp_deploy.node --acp "$B/models/acp" --student "$B/models/student_waist.onnx" --assist-on-start \
      --imu-on-pelvis --blackbox "$OUT/$n/bb" "$@" > "$OUT/$n/deploy.log" 2>&1; echo "$n node exit $?" >> "$OUT/exits.log"; wait; }
  one A sim; one B sim --no-health-log; one C real' _ "$OUT" "$B" "$REC" "$SECS" "$HERE"
python3 "$HERE/health_check.py" "$OUT" | tee "$OUT/RESULT.txt"
