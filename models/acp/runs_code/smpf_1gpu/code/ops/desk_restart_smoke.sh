#!/usr/bin/env bash
# Restart of the desktop straight-4x4 run with new code (2026-11-30): wait for the next 250-checkpoint, stop the trainer, run a
# 20-iteration smoke test of the current code in <run>_smoke (same flags, ACP_VMAX_CAP), gate it, write a TensorBoard restart marker,
# then REFREEZE=1 desk_run.sh start (resumes from latest.pt). Log: <run>/restart.log; markers RESTART_DONE / RESTART_FAILED.
#   bash desk_restart_smoke.sh <checkpoint iteration to wait for> <marker tag>
set -u
SRC=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
RUN=${RUN:-$HOME/acp_local_runs/s4x4}; SM=${RUN}_smoke; PY=$HOME/acp_local/env/bin/python; DATA=$HOME/acp_local_data
WAIT_IT=$1; TAG=$2; LOG=$RUN/restart.log
say() { echo "$(date +%FT%T) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; touch "$RUN/RESTART_FAILED"; exit 1; }
rm -f "$RUN/RESTART_DONE" "$RUN/RESTART_FAILED"
CK=$RUN/ckpt_$(printf %06d "$WAIT_IT").pt
say "waiting for $CK"
while [ ! -f "$CK" ]; do sleep 20; done; sleep 30
touch "$RUN/STOP"; say "STOP written"
while systemctl --user is-active --quiet acp-s4x4; do sleep 10; done
say "trainer stopped; last metrics it $(tail -1 "$RUN/metrics.jsonl" | cut -c1-20)"
LIT=$("$PY" -c "import torch; print(torch.load('$RUN/latest.pt', map_location='cpu', weights_only=False)['it'])")   # bytes differ (separate save)
[ "$LIT" = "$WAIT_IT" ] || fail "latest.pt is iteration $LIT, not $WAIT_IT"
# ---- smoke
rm -rf "$SM"; mkdir -p "$SM"
rsync -a --exclude='gear_sonic/data' --exclude='__pycache__' --exclude='*.pt' "$SRC/" "$SM/code/"
ln -s "$HOME/acp_local/code_test/gear_sonic/data" "$SM/code/gear_sonic/data"
cp "$RUN/latest.pt" "$SM/latest.pt"; cp "$RUN/approach_state.json" "$RUN/zone_state.json" "$SM/" 2>/dev/null
cd "$SM/code" || fail "no smoke code"
export X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 \
  ACP_GOAL_TURN_REPEAT=4 ACP_SET_W_MULT=pico1128:3,turn_place:3 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto \
  ACP_VMAX_CAP=0.5 ACP_ZONE=1 ACP_APPROACH=1 ACP_STRIKE_PERT=1 ACP_MAP_DELAY=1 ACP_MAP_DELAY_STEPS=5-7 ACP_TOOLS_DIR=$HOME/acp_local/tools \
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
say "smoke start"
systemd-run --user --scope -q -p MemoryMax=48G "$PY" -m acp.train --data "$DATA/cfg/stage3logsq_sets.json" --run "$SM" --envs 8192 \
  --iters $((WAIT_IT + 20)) --njmax 450 --resume --ckpt-every 250 --stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 \
  --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 256 --gate-signal probe \
  --ramp-gate 0 --init "$SM/latest.pt" --heartbeat "$SM/heartbeat.json" > "$SM/train.out" 2>&1
rc=$?; say "smoke exit rc=$rc"
"$PY" - "$SM/metrics.jsonl" "$WAIT_IT" > "$SM/smoke_check.txt" 2>&1 <<'EOF'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
it0 = int(sys.argv[2])
bad = [r["it"] for r in rows if any(isinstance(v, float) and not math.isfinite(v) for v in r.values())]
keys = ("approach/stall_rate", "approach/inplace_rate", "approach/lambda_stance_gap", "approach/rate_stance_gap",
        "approach/rate_face_before_lift", "raw/goal/app_pace_near_obstacle", "raw/goal/app_stall", "raw/goal/app_in_place", "goal/success",
        "approach/rate_swing_brush", "approach/lambda_swing_brush", "raw/goal/app_swing_brush")
print("rows", len(rows), "its", rows[0]["it"] if rows else None, rows[-1]["it"] if rows else None, "nonfinite rows", bad[:5])
for r in rows[-3:]:
    print({k: r.get(k) for k in ("it",) + keys})
ok = len(rows) >= 15 and not bad and all(k in rows[-1] for k in keys[:2] + ("approach/lambda_swing_brush", "raw/goal/app_swing_brush")) and rows[-1]["it"] >= it0 + 18
print("SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
[ $rc -eq 0 ] && grep -q "SMOKE PASS" "$SM/smoke_check.txt" || fail "smoke (rc $rc): $(tail -2 "$SM/smoke_check.txt" | tr '\n' ' ') $(tail -2 "$SM/train.out" | tr '\n' ' ')"
say "smoke PASS"
# ---- TensorBoard marker (a scalar whose tag names the change, at the restart iteration) and restart
"$PY" -c "import sys; sys.path.insert(0, '$SRC'); from acp import tblog; w = tblog.TB('$RUN/tb'); w.scalars($WAIT_IT, {'restart/$TAG': 1.0}); w.close()" \
  || say "TB marker failed (not fatal)"
cd "$SRC" && REFREEZE=1 bash "$SRC/ops/desk_run.sh" start >> "$LOG" 2>&1 || fail "desk_run start"
say "restarted from $WAIT_IT; code hash $(tail -1 "$RUN/code_hash.txt")"
touch "$RUN/RESTART_DONE"
