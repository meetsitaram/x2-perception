#!/usr/bin/env bash
# ACP fine-tune s3_v6 (user, 2026-11-27: "start training asap"; "Restart from the paused checkpoint with terrain only --- i would
# still like to at least have the domain randomization included"). From runs/s3_v2/latest.pt (26,592; optimiser kept, no input
# widening): stage 3 on data/cfg/stage3v5_sets.json (extended_v5 with the second stepping-stone design; walls / rails / posts as
# per-world solid boxes; no route with a wall on its line), ACP_DR2=1, goal-env reset joint noise 0.05 rad. No arm command, no
# side-hit terms. tmux: acp (supervise.sh, starts acp-backup), acp-export (a pair every 500 iterations).
#     bash /mnt/filesystem-g4/tracks/acp/code/ops/run_s3v6.sh [ITERS_MORE=6000]
set -u
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; RUN=$T/runs/s3_v6; INIT=$T/runs/s3_v2/latest.pt; MORE=${1:-6000}
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$INIT" | tail -1)
ITERS=$((IT0 + MORE)); mkdir -p $RUN
tmux has-session -t =acp 2>/dev/null && { echo "tmux session acp exists: not starting a second trainer"; exit 1; }
[ -f $RUN/latest.pt ] || cp -p $INIT $RUN/init_from_s3_v2.pt
ENVV="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto"   # ACP_TURN_LOOK (2026-11-28, user): torso lead + inner step first + no drift while turning at a station
EX="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/init_from_s3_v2.pt"
printf '%s DATA=%s\nEXTRA=%s\nfrom iteration %s to %s (36,000 envs); started %s\n' "$ENVV" "$T/data/cfg/stage3v5_sets.json" "$EX" "$IT0" "$ITERS" "$(date -u +%FT%TZ)" >> $RUN/launch_flags.txt
tmux new -d -s acp "env $ENVV DATA=$T/data/cfg/stage3v5_sets.json EXTRA='$EX' bash $T/code/supervise.sh $RUN 36000 $ITERS"
tmux has-session -t =acp-export 2>/dev/null || tmux new -d -s acp-export "RUN_NAME=s3_v6 bash $T/code/ops/export_s3v5.sh"
sleep 3; tmux ls; echo "s3_v6: $IT0 -> $ITERS"
