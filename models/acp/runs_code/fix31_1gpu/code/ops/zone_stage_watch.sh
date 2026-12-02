#!/usr/bin/env bash
# Stage-change reports of a buffer-zone run (CPU only): every 5 minutes, when <run>/zone_state.json has a new entry in its history,
# append the window summary (tools/zone_summary.py over the iterations since the previous entry) to <run>/stage_reports.txt.
#     tmux new -d -s acp-zwatch "bash /mnt/filesystem-g4/tracks/acp/code/ops/zone_stage_watch.sh <run>"
set -u
RUN=$1; T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; seen=0; last_it=0
while [ ! -f $RUN/STOP ]; do
  if [ -f $RUN/zone_state.json ]; then
    read n it < <(python3 -c "import json,sys; h=json.load(open(sys.argv[1])).get('history',[]); print(len(h), h[-1]['it'] if h else 0)" $RUN/zone_state.json)
    if [ "$n" -gt "$seen" ]; then
      { echo "=== $(date -u +%FT%TZ) history entry $n at iteration $it: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['history'][-1]['action'][:200])" $RUN/zone_state.json)";
        cd $T/code && $PY tools/zone_summary.py $RUN --from $((last_it > 0 ? last_it : 0)) --to $it; } >> $RUN/stage_reports.txt 2>&1
      seen=$n; last_it=$it
    fi
  fi
  sleep 300
done
