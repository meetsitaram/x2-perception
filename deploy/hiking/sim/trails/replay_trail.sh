#!/bin/bash
# replay_trail.sh <trail-id> [--full] [--before S] [--after S]: MuJoCo replay of one trail -> logs/trails/renders/<id>.mp4
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/../../../../config/x2p_paths.sh"   # X2P_PY: this repo's env, else gwbc-x2's (PAD_PYTHON wins)
exec systemd-run --user --quiet --wait --pipe -E MUJOCO_GL=egl -p MemoryMax=6G "${PAD_PYTHON:-$X2P_PY}" "$HERE/replay_trail.py" "$@"
