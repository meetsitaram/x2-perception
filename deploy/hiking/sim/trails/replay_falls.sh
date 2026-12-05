#!/bin/bash
# replay_falls.sh [--redo]: render every trail in logs/trails/index.txt that ended in a fall (last 10 s before it + 2 s after)
HERE="$(cd "$(dirname "$0")" && pwd)"; T="$HERE/../../logs/trails"
for id in $(grep "| YES" "$T/index.txt" | grep -v recording | awk -F'|' '{gsub(/ |\.npz/,"",$6); print $6}'); do
  [[ "$1" != --redo && -f "$T/renders/$id.mp4" ]] && { echo "have $T/renders/$id.mp4"; continue; }
  bash "$HERE/replay_trail.sh" "$id"
done
