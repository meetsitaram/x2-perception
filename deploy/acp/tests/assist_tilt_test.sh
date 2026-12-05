#!/usr/bin/env bash
# Assist from any start angle (user, 2026-12-04): the real acp_deploy.node against fake_bus.py with a torso pitch profile, no physics.
#   L  lying / sitting: pitch 80 deg for 6 s, lifted to upright by 9 s  -> ASSIST keeps going (no abort), the policy starts upright
#   F  upright at once, tips to 80 deg at 2 s (before the assist finishes) -> "tilt during the assist, after it was upright" -> DAMP
# usage: assist_tilt_test.sh OUT_DIR
set -euo pipefail
OUT="$(readlink -f "$1")"; mkdir -p "$OUT"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
B="${BUNDLE:-$HOME/acp_deploy_bundles/student_C_c_a_20261203}"
REC="${REC:-$HOME/acp_robot_logs/20261203_live_c_a/run_20261204_113259/joint_pos.csv}"
docker run --rm --name x2p_assist_tilt -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME:$HOME" -w "$REPO/deploy/hiking" --memory 8g --cpus 6 \
  -e ROS_DOMAIN_ID=75 -e ROS_LOCALHOST_ONLY=1 -e ROS_LOG_DIR="$OUT/ros" -e PYTHONUNBUFFERED=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e PYTHONPATH="$REPO/deploy/hiking:$REPO/deploy/acp:$HOME/.cache/x2-hiking-pydeps" "${IMAGE:-gr00t-x2sim:latest}" bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
  OUT="$1"; B="$2"; REC="$3"; T="$4"
  one() { local n="$1" prof="$2"; mkdir -p "$OUT/$n"
    python3 "$T/fake_bus.py" --header "$REC" --mode sim --seconds 26 --pitch "$prof" > "$OUT/$n/bus.log" 2>&1 &
    timeout -s INT 20 python3 -m acp_deploy.node --acp "$B/models/acp" --student "$B/models/student_waist.onnx" --assist-on-start \
      --imu-on-pelvis --no-health-log > "$OUT/$n/deploy.log" 2>&1 || true; wait; }
  one L "0:80,6:80,9:3"; one F "0:0,1.5:0,2.5:80"' _ "$OUT" "$B" "$REC" "$HERE"
for n in L F; do echo "== $n"; grep -aE "\-> |tilt|policy" "$OUT/$n/deploy.log" | grep -av "cmd +0" | sed -E "s/.*\]: //" | head -8; done
