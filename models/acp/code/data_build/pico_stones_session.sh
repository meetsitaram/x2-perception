#!/bin/bash
# A Pico session for stepping-stone reference motions (user, 2026-11-27: "lets connect the pico headset, and i can record some moves
# mimicing stepping stones"). Desktop only; nothing on the robot.
#   bash pico_stones_session.sh capture      # PC service + live viewer: A calibrate (stand straight, arms down), X start, Y stop+save
#   bash pico_stones_session.sh fit          # takes -> X2 clips -> stones fitted under every stance -> contact sheet for review
# Headset: XRoboToolkit client app pointed at this PC's IP, body tracking "Full body" with both ankle trackers paired.
# Takes: ~/pico_stone_takes/<date>/ (raw tapes in raw/). Moves to record: long deliberate steps (40-60 cm), a pause on each
# "stone", both feet together on one stone now and then, turns on a stone, stepping up / down onto a higher / lower one.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CAP=$HOME/Projects/x2-pico-capture; PY=$CAP/.venv_pico/bin/python; DAY=${PICO_DAY:-$(date +%Y%m%d)}
OUT=$HOME/pico_stone_takes/$DAY; mkdir -p "$OUT"
case "${1:-}" in
capture)
    if ! pgrep -x RoboticsServiceProcess >/dev/null && ! pgrep -f RoboticsServiceProcess >/dev/null; then
        echo "starting the XRoboToolkit PC service"; (cd /opt/apps/roboticsservice && bash runService.sh >/dev/null 2>&1); sleep 3
    fi
    echo "this PC's address for the headset app:"; ip -4 addr show | grep -oP 'inet \K192\.168\.[0-9.]+' | head -2
    cd "$CAP" && "$PY" scripts/pico_mocap.py --takes-dir "$OUT"
    ;;
fit)
    GW=$HOME/Projects/gwbc-x2/.venv/bin/python
    "$GW" "$HERE/pico_takes_to_clips.py" "$OUT" "$OUT/clips.pkl"
    STONEFIT_ALL=1 "$GW" "$HERE/gen_stonefit.py" "$OUT/clips.pkl" "$OUT/stonefit" | tail -3
    PYTHONPATH=$HOME/Projects/GR00T-WholeBodyControl/.venv/lib/python3.10/site-packages MUJOCO_GL=egl "$GW" "$HERE/render_stonefit.py" "$OUT/stonefit" "$OUT/render" 4 | tail -1
    echo "review: $OUT/render/sheet_0.jpg"
    ;;
*) echo "usage: $0 capture|fit"; exit 1;;
esac
