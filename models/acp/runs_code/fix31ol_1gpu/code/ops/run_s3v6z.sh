#!/usr/bin/env bash
# ACP buffer-zone fine-tune s3_v6z (user, 2026-11-29: "we need to slowly introduce penalty buffer zone on the approaching side of
# obstacles in incremental manner ... these buffer zones are privileged data that only available in training and evaluation criteria
# but never go into the model run"; "smaller buffer zones initially and gradually increase the buffer area"; "use a gaussian kind of
# area for the buffer zone"). Same data, code and flags as s3_v6f (the fork it starts from), plus ACP_ZONE=1 and the stage controller
# (acp/zones.py, models/acp/SWITCHES.md). A separate run folder; runs/s3_v6 and runs/s3_v6f are not touched (one GPU job per node).
#     RUN_NAME=s3_v6z EXPORT=1 ZENV="ACP_ZONE_STAGE=0" bash /mnt/filesystem-g4/tracks/acp/code/ops/run_s3v6z.sh <FROM_CKPT> [ITERS_MORE=3000]
set -u
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; RUNN=${RUN_NAME:-s3_v6z}; RUN=$T/runs/$RUNN; FROM=${1:?checkpoint to fork from}; MORE=${2:-3000}
tmux has-session -t =acp 2>/dev/null && { echo "tmux session acp exists: not starting a second trainer"; exit 1; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy: not starting"; exit 1; }
mkdir -p $RUN
[ -f $RUN/latest.pt ] || { cp -p "$FROM" $RUN/forked_from_$(basename "$FROM"); cp -p "$FROM" $RUN/latest.pt; }
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$RUN/forked_from_$(basename "$FROM")" | tail -1)
ITERS=$((IT0 + MORE))
ENVV="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 ACP_GOAL_TURN_REPEAT=4 ACP_SET_W_MULT=pico1128:3,turn_place:3 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto ACP_ZONE=1 ${ZENV:-}"
EX="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/latest.pt"
printf '%s DATA=%s\nEXTRA=%s\nforked from %s; from iteration %s to %s (36,000 envs); started %s\n' "$ENVV" "$T/data/cfg/stage3v5_sets.json" "$EX" "$FROM" "$IT0" "$ITERS" "$(date -u +%FT%TZ)" >> $RUN/launch_flags.txt
tmux new -d -s acp "env $ENVV DATA=$T/data/cfg/stage3v5_sets.json EXTRA='$EX' bash $T/code/supervise.sh $RUN 36000 $ITERS"
if [ "${EXPORT:-1}" = 1 ]; then tmux has-session -t =acp-export-z 2>/dev/null || tmux new -d -s acp-export-z "RUN_NAME=$RUNN bash $T/code/ops/export_s3v5.sh"; fi
sleep 3; tmux ls; echo "$RUNN: $IT0 -> $ITERS"
