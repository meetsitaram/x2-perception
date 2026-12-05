#!/usr/bin/env bash
# ACP FOCUS fork s3_v6f (user, 2026-11-28: "have a forked model version of planner and tracker that focus heavily on in place turns
# and stepping stone categories and see how they improve. If we can get good improvements, we can take the successful motions and
# feed them back to our regular planner and tracker. Reason for asking forked versions is that heavy focus on specific family of
# motions can hurt overall results"). A separate run folder: runs/s3_v6 (the regular pair) is not touched and stays paused while
# this runs (one GPU job per node). Same data, code and flags as s3_v6, plus the focus switches (models/acp/SWITCHES.md):
#   (2026-11-28 17:50: stepping stones back to a fair share, 1 of 23 families - user: "Continue from fork and lets them have fare share
#   like others"; they are not needed for the competition and the time-out fix is what they were missing)
#   ACP_GOAL_TURN_REPEAT=4  a route with a turn in place is drawn 4 times as often within its family and level
#   ACP_SET_W_MULT          the Pico 2026-11-28 sets x3, the old turn clips x3 (about half of the reference sampling)
#     bash /mnt/filesystem-g4/tracks/acp/code/ops/run_s3v6f.sh <FROM_CKPT of runs/s3_v6> [ITERS_MORE=3000]
set -u
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; RUN=$T/runs/s3_v6f; FROM=${1:?checkpoint to fork from}; MORE=${2:-3000}
tmux has-session -t =acp 2>/dev/null && { echo "tmux session acp exists: not starting a second trainer"; exit 1; }
mkdir -p $RUN
[ -f $RUN/latest.pt ] || { cp -p "$FROM" $RUN/forked_from_$(basename "$FROM"); cp -p "$FROM" $RUN/latest.pt; }
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$RUN/forked_from_$(basename "$FROM")" | tail -1)
ITERS=$((IT0 + MORE))
ENVV="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 ACP_GOAL_TURN_REPEAT=4 ACP_SET_W_MULT=pico1128:3,turn_place:3 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto"
EX="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/latest.pt"
printf '%s DATA=%s\nEXTRA=%s\nforked from %s; from iteration %s to %s (36,000 envs); started %s\n' "$ENVV" "$T/data/cfg/stage3v5_sets.json" "$EX" "$FROM" "$IT0" "$ITERS" "$(date -u +%FT%TZ)" >> $RUN/launch_flags.txt
tmux new -d -s acp "env $ENVV DATA=$T/data/cfg/stage3v5_sets.json EXTRA='$EX' bash $T/code/supervise.sh $RUN 36000 $ITERS"
tmux has-session -t =acp-export-f 2>/dev/null || tmux new -d -s acp-export-f "RUN_NAME=s3_v6f bash $T/code/ops/export_s3v5.sh"
sleep 3; tmux ls; echo "s3_v6f: $IT0 -> $ITERS"
