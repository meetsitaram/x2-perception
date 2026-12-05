#!/bin/bash
# Keeps the sidecar trail recorder attached to whatever gamepad sim is running (container x2hiking). Every 5 s: if the sim
# container changed (restart) or the recorder died, stop the old recorder (it saves its open trail on SIGTERM) and start a new
# one on the newest log folder. Runs as systemd --user unit acp-trail-rec (start_trail_rec.sh).
HERE="$(cd "$(dirname "$0")" && pwd)"; LOGS="$(cd "$HERE/../../logs" && pwd)"; mkdir -p "$LOGS/trails"
LOG="$LOGS/trails/recorder.log"; CUR=""
trap 'docker stop -t 8 x2hiking_rec >/dev/null 2>&1; exit 0' TERM INT
while true; do
  SIM=$(docker inspect -f '{{.Id}}' x2hiking 2>/dev/null)
  REC=$(docker inspect -f '{{.State.Running}}' x2hiking_rec 2>/dev/null)
  if [[ -n "$SIM" && ( "$SIM" != "$CUR" || "$REC" != true ) ]]; then
    docker stop -t 8 x2hiking_rec >/dev/null 2>&1; docker rm -f x2hiking_rec >/dev/null 2>&1
    sleep 3   # let the new sim's logs appear
    S=$(ls -dt "$LOGS"/2026*/ | head -1); S="${S%/}"
    IMAGE=$(docker inspect -f '{{.Config.Image}}' x2hiking)
    echo "$(date '+%F %T') supervisor: attaching to sim ${SIM:0:12}, session $S" >> "$LOG"
    docker run -d --rm --name x2hiking_rec -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME:$HOME" -v /usr/share/zoneinfo:/usr/share/zoneinfo:ro \
      -e TZ=America/Los_Angeles --network host --ipc container:x2hiking --memory 3g \
      -e ROS_DOMAIN_ID=73 -e ROS_LOCALHOST_ONLY=1 -e ROS_LOG_DIR=/tmp -e PYTHONUNBUFFERED=1 "$IMAGE" bash -c "
        source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
        exec python3 '$HERE/trail_rec.py' --pad-log '$S/pad.log' --deploy-log '$S/deploy.log' >> '$LOG' 2>&1" >/dev/null && CUR="$SIM"
  elif [[ -z "$SIM" && "$REC" == true ]]; then
    echo "$(date '+%F %T') supervisor: sim gone, stopping recorder" >> "$LOG"; docker stop -t 8 x2hiking_rec >/dev/null 2>&1; CUR=""
  fi
  sleep 5
done
