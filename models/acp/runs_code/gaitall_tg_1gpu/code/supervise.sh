#!/usr/bin/env bash
# Supervisor for one ACP training run: start, watch for stalls, auto-resume from latest.pt, heartbeat.
#   tmux new -d -s acp "bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh <run_dir> <envs> <iters>"
# Stop for good: touch <run_dir>/STOP (the supervisor kills the trainer and exits).
set -u
RUN=$1; ENVS=${2:-12000}; ITERS=${3:-30000}
CODE=${ACP_CODE:-/mnt/filesystem-g4/tracks/acp/code}   # a run's frozen copy (2026-11-30: the 8-GPU run uses <run>/code_frozen)
PY=$HOME/acp_env/bin/python
HB=${ACP_HB:-/mnt/filesystem-g4/status/acp.json}
STALL_S=900          # no new log line for this long = stalled (the first iteration compiles: allow START_S)
START_S=1800
mkdir -p "$RUN"
[ "${ACP_BACKUP:-1}" = 1 ] && { tmux has-session -t =acp-backup 2>/dev/null || tmux new -d -s acp-backup "bash $CODE/backup.sh"; }   # backup loop (backup.sh); ACP_BACKUP=0: none
LOG=$RUN/train.out
SUP=$RUN/supervisor.log
say() { echo "$(date +%FT%T) $*" | tee -a "$SUP"; }
# sim realism gate before the first start (acp/realism_gate.py; config/sim_realism.yaml): a refusal stops here, never a restart loop
(cd "$CODE" && "$PY" -m acp.realism_gate --data "${DATA:-cfg/stage1_sets.json}" --run "$RUN") >> "$SUP" 2>&1 || { say "SIM REALISM GATE REFUSED: see $SUP"; exit 3; }
restarts=0
while true; do
  [ -f "$RUN/STOP" ] && { say "STOP file found, exiting"; exit 0; }
  if [ -f "$RUN/ckpt_$(printf %06d "$ITERS").pt" ]; then say "run complete"; exit 0; fi
  if nvidia-smi ${ACP_GPUS:+-i "$ACP_GPUS"} --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    say "GPU is busy with another process, waiting"; sleep 60; continue
  fi
  say "starting trainer (restart $restarts)"
  TARGS="--data ${DATA:-cfg/stage1_sets.json} --run $RUN --envs $ENVS --iters $ITERS --njmax ${NJMAX:-450} --resume ${EXTRA:-}"
  if [ "${ACP_NGPU:-1}" -gt 1 ]; then       # multi-GPU (acp/dist.py): ACP_NGPU=4 ACP_GPUS=0,1,2,3; --envs is then the total over the GPUs
    # the training flags go to the ranks in ACP_TRAIN_ARGS (torchrun's parser rejects "--run" as an ambiguous prefix of its options)
    # exec: $! is torchrun itself, so a STOP / stall kill reaches it (2026-12-01: with "cd && ... &" the kill hit the subshell and
    # left torchrun and its 8 ranks running outside any unit, ft1 smoke)
    ( cd "$CODE" && exec env OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_RANK_LOG_DIR="$RUN" ACP_TRAIN_ARGS="$TARGS" \
      "$(dirname "$PY")/torchrun" --standalone --nproc_per_node "$ACP_NGPU" --no-python bash "$CODE/ops/dist_rank.sh" "$PY" >> "$LOG" 2>&1 ) &
  else
    ( cd "$CODE" && exec env OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 "$PY" -m acp.train $TARGS >> "$LOG" 2>&1 ) &
  fi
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
  if [ $restarts -ge 20 ]; then say "20 restarts, giving up"; exit 1; fi
  sleep 20
done
