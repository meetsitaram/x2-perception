#!/usr/bin/env bash
# The extended_v5 fine-tune of ACP (coordinator, 2026-11-27; user: train on the Nebius RTX PRO 6000, evaluate on the desktop 5090).
# Written in the repo and copied to the node (user rule: no code edits on the node). Starts two tmux sessions on the node:
#   acp         code/supervise.sh on runs/s3_v5 (auto-resume, stall restarts, starts the backup loop), from s3_v2/latest.pt
#   acp-export  a pair export (actor.npz + planner ONNX + card) every EXPORT_EVERY iterations, for the desktop's evals
#     bash /mnt/filesystem-g4/tracks/acp/code/ops/run_s3v5.sh [ITERS_MORE=6000]
# Run: stage 3 with the paused s3_v2 flags (launch_flags.txt) on data/cfg/stage3v5_sets.json (goal tiles v2c + 3,747 extended_v5
# tiles on one raster), arm command (ACP_ARM_CMD=1, inputs widened on load) and the second randomisation round (ACP_DR2=1).
# Stage-3 bookkeeping (s3_start, curriculum levels, V_fs) carries over from s3_v2, so the 500-iteration warm-up does not run again;
# the widened inputs start at zero weight, so the critics' values are unchanged at the switch.
set -u
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; RUN=$T/runs/s3_v5; INIT=$T/runs/s3_v2/latest.pt
MORE=${1:-6000}; EXPORT_EVERY=${EXPORT_EVERY:-500}
[ -f $T/runs/s3v5_checks/DONE ] && grep -q "REGRESSION PASS" $T/runs/s3v5_checks/regression.txt && grep -q "SMOKE PASS" $T/runs/s3v5_checks/smoke.txt \
  || { echo "pre-launch checks have not passed (runs/s3v5_checks): not starting"; exit 1; }
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$INIT" | tail -1)
ITERS=$((IT0 + MORE)); mkdir -p $RUN; rm -f $T/runs/ACP_PAUSED.active
cp -p $INIT $RUN/init_from_s3_v2.pt
cat > $RUN/launch_flags.txt <<EOF
X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_ARM_CMD=1 ACP_DR2=1 ACP_CLEAN_HINDSIGHT=1 DATA=$T/data/cfg/stage3v5_sets.json
EXTRA=--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/init_from_s3_v2.pt
from iteration $IT0 to $ITERS (36,000 envs); started $(date -u +%FT%TZ)
EOF
tmux has-session -t acp 2>/dev/null && { echo "tmux session acp exists: not starting a second trainer"; exit 1; }
tmux new -d -s acp "env X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_ARM_CMD=1 ACP_DR2=1 ACP_CLEAN_HINDSIGHT=1 \
  DATA=$T/data/cfg/stage3v5_sets.json EXTRA='--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/init_from_s3_v2.pt' \
  bash $T/code/supervise.sh $RUN 36000 $ITERS"
# exports: every EXPORT_EVERY iterations of s3_v5 (CPU, low priority), with the arm-command input layout
tmux has-session -t acp-export 2>/dev/null || tmux new -d -s acp-export "while true; do
  for CK in \$(ls $RUN/ckpt_*.pt 2>/dev/null | sort); do
    IT=\$((10#\$(basename \$CK .pt | cut -d_ -f2))); [ \$(( (IT - $IT0) % $EXPORT_EVERY )) -ne 0 ] && continue
    D=$T/eval/pair_s3_v5_\$(printf %06d \$IT); [ -f \$D/DONE ] || [ -f \$D/EXPORT_FAILED ] && continue
    [ \$(( \$(date +%s) - \$(stat -c %Y \$CK) )) -lt 60 ] && continue
    ACP_ARM_CMD=1 timeout 3600 taskset -c 16-23 nice -n 19 bash $T/code/ops/export_pair.sh $RUN \$IT >> $T/eval/export_s3_v5.log 2>&1 || echo \"export failed rc \$?\" > \$D/EXPORT_FAILED
  done; sleep 300; done"
sleep 3; tmux ls; echo "s3_v5: $IT0 -> $ITERS"
