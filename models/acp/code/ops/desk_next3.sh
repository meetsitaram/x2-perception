#!/usr/bin/env bash
# next3 (2026-11-30 late): desk_next2.sh with ACP_STABLE_MULT instead of the additive stable_walk (flags ops/next3_flags.env), units acp-next3*, run ~/acp_local_runs/next3. Was next2: desk_next1.sh with run dir ~/acp_local_runs/next3, units acp-next3 / acp-next3-score, flags ops/next3_flags.env
# (next1 + walk-quality switches ACP_SPEED_BAND / ACP_STABLE_WALK / ACP_GOAL_STAND_CAP, acp/next_terms.py 5-7), preflight_next2.py
# and the CPU reward table tools/reward_table_next2.py. Same release start (23,000) and the same per-checkpoint scorer.
# next1 run on the DESKTOP RTX 5090 (2026-11-30 late, user-approved LOCAL test of docs/EXPERIMENTS_4X4_LIFT.md "Plan for the next
# run"): single GPU, from release s3_v2 23,000, all extended_v5 solid routes with equal family shares, switches in ops/next3_flags.env
# (new terms: acp/next_terms.py). Copy of desk_run.sh (the s4x4 run) with its own unit names, run dir and flags.
#   bash desk_next3.sh preflight                       freeze code, CPU-free checks: unit tests, preflight_next2.py on the GPU
#   bash desk_next3.sh start   [ENVS=8192] [MORE=6000]     trainer unit acp-next3 (supervisor: resume from latest.pt) + scorer unit acp-next3-score
#   REFREEZE=1 bash desk_next3.sh start                  restart with the current code (old code_frozen kept as code_frozen_<stamp>)
#   bash desk_next3.sh stop                               (touch <run>/STOP; the supervisor stops the trainer)
# Run folder ~/acp_local_runs/next3 (outside the repo); code frozen into <run>/code_frozen at the first start (code_hash.txt).
# Data: ~/acp_local_data (copied read-only from the node 2026-11-30), cfg stage3next1_sets.json (v5s, local paths). Desktop RAM cap: MemoryMax 48G.
set -u
SELF=$(readlink -f "$0")
W=$(cd "$(dirname "$0")/../../../.." && pwd); SRC=$W/models/acp/code
RUN=${RUN:-$HOME/acp_local_runs/next3}; PY=$HOME/acp_local/env/bin/python; DATA=$HOME/acp_local_data
ENVS=${ENVS:-8192}; INIT=$DATA/ckpt/ckpt_023000.pt; IT0=23000; ITERS=$((IT0 + ${MORE:-6000}))
case "${1:-}" in
stop) touch "$RUN/STOP"; echo "STOP written"; exit 0;;
start) ;;
supervise)  # internal: the trainer loop (inside unit acp-next3)
  cd "$RUN/code_frozen"
  export $(grep -v '^#' "$RUN/code_frozen/ops/next3_flags.env" | tr '\n' ' ') ACP_TOOLS_DIR=$HOME/acp_local/tools
  n=0
  while [ ! -f "$RUN/STOP" ] && [ ! -f "$RUN/ckpt_$(printf %06d $ITERS).pt" ]; do
    echo "$(date +%FT%T) start trainer (restart $n)" >> "$RUN/supervisor.log"
    [ -f "$RUN/latest.pt" ] || cp "$INIT" "$RUN/latest.pt"
    "$PY" -m acp.train --data "$DATA/cfg/${DCFG:-stage3next1_sets.json}" --run "$RUN" --envs "$ENVS" --iters "$ITERS" --njmax 450 --resume \
      --ckpt-every ${CKPT_EVERY:-250} --stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 \
      --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 256 --gate-signal probe --ramp-gate 0 \
      --init "$RUN/latest.pt" --heartbeat "$RUN/heartbeat.json" >> "$RUN/train.out" 2>&1 &
    pid=$!; t_start=$(date +%s)   # next3 fix: a missing metrics.jsonl counts from the trainer start (was 0 = killed after 30 s)
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      [ -f "$RUN/STOP" ] && { kill $pid; sleep 10; kill -9 $pid 2>/dev/null; break; }
      last=$(stat -c %Y "$RUN/metrics.jsonl" 2>/dev/null || echo $t_start); now=$(date +%s)
      if [ $((now - last)) -gt 1800 ]; then echo "$(date +%FT%T) stalled, killing" >> "$RUN/supervisor.log"; kill $pid; sleep 10; kill -9 $pid 2>/dev/null; fi
    done
    wait $pid; echo "$(date +%FT%T) trainer exited rc=$?" >> "$RUN/supervisor.log"
    n=$((n + 1)); [ $n -ge 10 ] && { echo "10 restarts, giving up" >> "$RUN/supervisor.log"; exit 1; }
    sleep 20
  done
  exit 0;;
score)      # internal: export + deploy-sim scoring of every checkpoint at a multiple of 250 (inside unit acp-next3-score)
  while true; do
    for CK in $(ls "$RUN"/ckpt_*.pt 2>/dev/null | sort); do
      IT=$((10#$(basename "$CK" .pt | cut -d_ -f2))); [ $((IT % ${SCORE_EVERY:-250})) -ne 0 ] && continue
      O=$RUN/scores/$(printf %06d $IT); [ -f "$O/next1_summary.json" ] && continue
      [ $(( $(date +%s) - $(stat -c %Y "$CK") )) -lt 60 ] && continue
      D=$RUN/pairs/pair_$(printf %06d $IT)
      if [ ! -f "$D/tracker.onnx" ]; then
        mkdir -p "$D"; cp "$CK" "$D/tracker_ckpt_$(printf %06d $IT).pt"
        systemd-run --user --scope -q -p MemoryMax=12G env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 bash "$SRC/ops/desk_export.sh" "$D" "$RUN/code_frozen" >> "$RUN/export.log" 2>&1 \
          || { echo "$(date +%FT%T) export $IT failed" >> "$RUN/export.log"; continue; }
      fi
      bash "$SRC/ops/desk_score_next1.sh" "$D" "$O" "$IT" "$RUN" "next3 desktop" >> "$RUN/score.log" 2>&1
    done
    sleep 300
  done;;
preflight) ;;
*) echo "usage: desk_next3.sh preflight|start|stop"; exit 1;;
esac
freeze() {
  mkdir -p "$RUN"
  if [ -d "$RUN/code_frozen" ] && [ "${REFREEZE:-0}" = 1 ]; then   # restart with new code: keep the old frozen copy and its hash
    st=$(date +%Y%m%d_%H%M); mv "$RUN/code_frozen" "$RUN/code_frozen_$st"; mv "$RUN/code_hash.txt" "$RUN/code_hash_$st.txt"
  fi
  if [ ! -d "$RUN/code_frozen" ]; then
    rsync -a --exclude='gear_sonic/data' --exclude='__pycache__' --exclude='*.pt' "$SRC/" "$RUN/code_frozen/"
    ln -s "$HOME/acp_local/code_test/gear_sonic/data" "$RUN/code_frozen/gear_sonic/data"
    (cd "$RUN/code_frozen" && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > "$RUN/code_hash.txt")
    echo "combined $(cut -d' ' -f1 "$RUN/code_hash.txt" | sha256sum | cut -c1-16)  $(git -C "$W" rev-parse --short HEAD) + working tree" >> "$RUN/code_hash.txt"
  fi
}
if [ "$1" = preflight ]; then
  freeze; O=$RUN/preflight; mkdir -p "$O"; rm -f "$O/DONE" "$O/FAILED"
  cd "$RUN/code_frozen"
  { CUDA_VISIBLE_DEVICES= "$PY" -m acp.next_terms_test && CUDA_VISIBLE_DEVICES= "$PY" -m acp.approach_terms_test && "$PY" tools/reward_table_next2.py 6; } > "$O/unit_tests.txt" 2>&1 || { echo "unit tests failed"; exit 1; }
  systemd-run --user --unit acp-next3-preflight -p MemoryMax=40G --working-directory="$RUN/code_frozen" \
    bash -c "export \$(grep -v '^#' ops/next3_flags.env | tr '\\n' ' ') ACP_TOOLS_DIR=$HOME/acp_local/tools; $PY tools/preflight_next2.py $INIT $DATA/cfg/${DCFG:-stage3next1_sets.json} $O/preflight.json ${PER:-16} ${STEPS:-750} > $O/preflight.txt 2>&1 && touch $O/DONE || touch $O/FAILED"
  echo "preflight started (unit acp-next3-preflight), output $O"; exit 0
fi
# ---- start
systemctl --user is-active --quiet acp-next3 && { echo "acp-next3 is running"; exit 1; }
mkdir -p "$RUN"; rm -f "$RUN/STOP"
freeze
[ -f "$RUN/preflight/DONE" ] || { echo "run 'desk_next3.sh preflight' first (no $RUN/preflight/DONE)"; exit 1; }
printf 'started %s envs %s iters %s->%s init %s data %s\n' "$(date +%FT%T)" "$ENVS" "$IT0" "$ITERS" "$INIT" "$DATA/cfg/${DCFG:-stage3next1_sets.json}" >> "$RUN/launch_flags.txt"
# sim realism gate (config/sim_realism.yaml, acp/realism_gate.py; 2026-11-30, same as desk_next1.sh): refuses before the unit starts
export SIM_REALISM_CONFIG=${SIM_REALISM_CONFIG:-$W/config/sim_realism.yaml}
(cd "$RUN/code_frozen" && export $(grep -v '^#' ops/next3_flags.env | tr '\n' ' ') ACP_TOOLS_DIR=$RUN/code_frozen/tools && \
  "$PY" -m acp.realism_gate --data "$DATA/cfg/${DCFG:-stage3next1_sets.json}" --run "$RUN") || { echo "SIM REALISM GATE REFUSED (see above)"; exit 3; }
systemd-run --user --unit acp-next3 -p MemoryMax=48G -E SIM_REALISM_CONFIG=$SIM_REALISM_CONFIG -E DCFG=${DCFG:-stage3next1_sets.json} -E ENVS=$ENVS -E MORE=${MORE:-6000} -E RUN=$RUN -E CKPT_EVERY=${CKPT_EVERY:-250} bash "$RUN/code_frozen/ops/desk_next3.sh" supervise
systemctl --user is-active --quiet acp-next3-score || systemd-run --user --unit acp-next3-score -p MemoryMax=24G -p Nice=10 -E RUN=$RUN -E SCORE_EVERY=${SCORE_EVERY:-250} bash "$SELF" score
echo "acp-next3: $ENVS envs, $IT0 -> $ITERS, run $RUN"
