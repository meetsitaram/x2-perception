#!/bin/bash
# PC2 ONLY (run on the robot by the user; see deploy/acp/robot/STANDALONE_SWITCH.md). Builds this repo's own Python env for the
# deploy code, in place of SONIC's /home/run/gear-sonic/venv. Changes nothing that runs: the launch scripts keep SONIC's venv
# until the switch-over marker ~/.x2p_standalone exists (config/x2p_paths.sh).
#   bash setup/pc2_env.sh [VENV_DIR]        default ~/x2p_venv
# Versions: each package of setup/requirements-pc2.txt is pinned to the version in SONIC's venv when that venv exists (the
# versions the robot has run with); otherwise the ranges in the file. onnxruntime-gpu (Jetson, aarch64): from a wheel file
# (X2P_ORT_WHEEL=/path/onnxruntime_gpu-*.whl), else the newest onnxruntime_gpu-*-linux_aarch64.whl under ~/.cache/pip or ~/
# (where SONIC's install left it, if it did), else X2P_JETSON_INDEX (an extra index URL you choose).
# Ends with an import check (and the CUDA provider check) and writes <venv>/.x2p_ok.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${1:-$HOME/x2p_venv}"
SONIC_VENV="${SONIC_VENV:-/home/run/gear-sonic/venv}"
PYBIN="${PYBIN:-/usr/bin/python3.10}"
[ "$(uname -m)" = aarch64 ] || echo "warning: not aarch64 ($(uname -m)); this script is meant for PC2"
[ -x "$VENV/bin/python" ] || "$PYBIN" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade "pip<26"
PINS="$(mktemp)"; trap 'rm -f "$PINS" "$PINS.sonic"' EXIT
if [ -x "$SONIC_VENV/bin/python" ]; then "$SONIC_VENV/bin/python" -m pip freeze 2>/dev/null > "$PINS.sonic" || true; else : > "$PINS.sonic"; fi
cp "$PINS.sonic" "$VENV/sonic_venv_freeze.txt"   # record of what SONIC's venv held
ORT_SPEC=""
while read -r line; do
  name="$(echo "$line" | sed 's/#.*//; s/[<>=! ].*//' | tr -d ' ')"; [ -n "$name" ] || continue
  pinned="$(grep -i -E "^${name//-/[-_]}==" "$PINS.sonic" | head -1 || true)"
  spec="${pinned:-$(echo "$line" | sed 's/#.*//' | tr -d ' ')}"
  if [ "$name" = onnxruntime-gpu ]; then ORT_SPEC="$spec"; else echo "$spec" >> "$PINS"; fi
done < "$HERE/requirements-pc2.txt"
echo "installing:"; cat "$PINS"; echo "onnxruntime: $ORT_SPEC"
"$VENV/bin/python" -m pip install -r "$PINS"
WHEEL="${X2P_ORT_WHEEL:-$(find "$HOME/.cache/pip" "$HOME" -maxdepth 4 -name 'onnxruntime_gpu-*-linux_aarch64.whl' 2>/dev/null | sort | tail -1 || true)}"
if [ -n "$WHEEL" ] && [ -f "$WHEEL" ]; then "$VENV/bin/python" -m pip install "$WHEEL"
elif [ -n "${X2P_JETSON_INDEX:-}" ]; then "$VENV/bin/python" -m pip install --extra-index-url "$X2P_JETSON_INDEX" "$ORT_SPEC"
else echo "no onnxruntime-gpu wheel found: set X2P_ORT_WHEEL=/path/to/onnxruntime_gpu-...whl or X2P_JETSON_INDEX=<index URL>" >&2; exit 1; fi
AIMDK=/agibot/software/housekeeper/bin/aimdk_msgs
PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:$AIMDK/local/lib/python3.10/dist-packages:${PYTHONPATH:-}" \
LD_LIBRARY_PATH="/opt/ros/humble/lib:$AIMDK/lib:${LD_LIBRARY_PATH:-}" "$VENV/bin/python" - <<'EOF'
import numpy, zmq, pygame, cv2, onnxruntime as ort  # noqa: F401
print("imports ok: numpy", numpy.__version__, "onnxruntime", ort.__version__, "providers", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers(), "no CUDA provider: --accel cuda would fall back to CPU"
try:
    import rclpy, sensor_msgs.msg, aimdk_msgs  # noqa: F401
    print("ROS + aimdk_msgs importable")
except ImportError as e:
    print("ROS import check failed (source /opt/ros/humble/setup.bash first?):", e); raise
EOF
date -u +%FT%TZ > "$VENV/.x2p_ok"
echo "PC2 env ready: $VENV. Still inactive: the launch scripts switch to it only after touch ~/.x2p_standalone (STANDALONE_SWITCH.md)."
