#!/bin/bash
# replay_trail.sh <trail-id> [--full] [--before S] [--after S]: MuJoCo replay of one trail -> logs/trails/renders/<id>.mp4
HERE="$(cd "$(dirname "$0")" && pwd)"
exec systemd-run --user --quiet --wait --pipe -E MUJOCO_GL=egl -p MemoryMax=6G "${PAD_PYTHON:-$HOME/Projects/gwbc-x2/.venv/bin/python}" "$HERE/replay_trail.py" "$@"
