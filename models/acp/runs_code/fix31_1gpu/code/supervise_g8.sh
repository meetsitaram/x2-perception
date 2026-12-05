#!/usr/bin/env bash
# Supervisor for one ACP training run on the 8-GPU node (copy of supervise.sh, 2026-11-30: one job per GPU): the GPU is the one in
# CUDA_VISIBLE_DEVICES (the busy check looks at that card only), the heartbeat is per run (status/acp_<run>.json), the trainer is
# pinned to CPU_SET (taskset), and no backup loop is started here (ACP_BACKUP=1 to start one).
#   tmux new -d -s acp "bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh <run_dir> <envs> <iters>"
# Stop for good: touch <run_dir>/STOP (the supervisor kills the trainer and exits).
set -u
RUN=$1; ENVS=${2:-12000}; ITERS=${3:-30000}
CODE=/mnt/filesystem-g4/tracks/acp/code
PY=$HOME/acp_env/bin/python
HB=/mnt/filesystem-g4/status/acp_$(basename "$RUN").json
STALL_S=900          # no new log line for this long = stalled (the first iteration compiles: allow START_S)
START_S=1800
mkdir -p "$RUN"
[ "${ACP_BACKUP:-0}" = 1 ] && { tmux has-session -t =acp-backup 2>/dev/null || tmux new -d -s acp-backup "bash $CODE/backup.sh"; }
LOG=$RUN/train.out
SUP=$RUN/supervisor.log
say() { echo "$(date +%FT%T) $*" | tee -a "$SUP"; }
# sim realism gate before the first start (acp/realism_gate.py; config/sim_realism.yaml): a refusal stops here, never a restart loop
(cd "$CODE" && "$PY" -m acp.realism_gate --data "${DATA:-cfg/stage1_sets.json}" --run "$RUN") >> "$SUP" 2>&1 || { say "SIM REALISM GATE REFUSED: see $SUP"; exit 3; }
restarts=0
while true; do
  [ -f "$RUN/STOP" ] && { say "STOP file found, exiting"; exit 0; }
  if [ -f "$RUN/ckpt_$(printf %06d "$ITERS").pt" ]; then say "run complete"; exit 0; fi
  if nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?one GPU per job}" --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    say "GPU is busy with another process, waiting"; sleep 60; continue
  fi
  say "starting trainer (restart $restarts)"
  cd "$CODE" && OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 numactl --cpunodebind="${NUMA_NODE:-0}" --membind="${NUMA_NODE:-0}" taskset -c "${CPU_SET:-0-191}" "$PY" -m acp.train --heartbeat "$HB" --data "${DATA:-cfg/stage1_sets.json}" --run "$RUN" \
      --envs "$ENVS" --iters "$ITERS" --njmax "${NJMAX:-450}" --resume ${EXTRA:-} >> "$LOG" 2>&1 &
  pid=$!
  started=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    [ -f "$RUN/STOP" ] && { say "STOP file found, killing trainer $pid"; kill $pid; sleep 5; kill -9 $pid 2>/dev/null; exit 0; }
    now=$(date +%s)
    last=$(stat -c %Y "$RUN/log.jsonl" 2>/dev/null || echo 0)
    [ "$last" -lt "$started" ] && { limit=$START_S; ref=$started; } || { limit=$STALL_S; ref=$last; }
    if [ $((now - ref)) -gt $limit ]; then
      say "stalled ($((now - ref)) s without progress), killing trainer $pid"
      kill $pid; sleep 10; kill -9 $pid 2>/dev/null
      break
    fi
  done
  wait $pid 2>/dev/null; rc=$?
  say "trainer exited rc=$rc"
  restarts=$((restarts + 1))
  printf '{"track":"acp","state":"restarting","run":"%s","restarts":%d,"last_exit":%d,"unix":%d,"time":"%s"}\n' "$RUN" $restarts $rc "$(date +%s)" "$(date +%FT%T%z)" > "$HB.tmp" && mv "$HB.tmp" "$HB"
  echo "$(date +%s)" >> "$RUN/restart_times"
  if [ $(awk -v now=$(date +%s) 'now - $1 < 3600' "$RUN/restart_times" | wc -l) -gt 2 ]; then say "more than 2 restarts in an hour, giving up (watchdog takes over)"; touch "$RUN/GAVE_UP"; exit 3; fi
  sleep 20
done
