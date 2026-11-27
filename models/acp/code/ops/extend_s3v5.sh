#!/usr/bin/env bash
# Extend the s3_v5 fine-tune (user, 2026-11-27: "Keep training acp until we reach that 98 to 99 % success rate"). Written in the
# repo, copied to the node. When the supervisor has finished (ckpt at its last iteration, tmux session acp gone), start it again
# on the same run with a later end: it resumes from runs/s3_v5/latest.pt with the same flags (launch_flags.txt).
#     bash /mnt/filesystem-g4/tracks/acp/code/ops/extend_s3v5.sh NEW_END_ITERATION
set -u
T=/mnt/filesystem-g4/tracks/acp; RUN=$T/runs/s3_v5; END=$1
tmux has-session -t acp 2>/dev/null && { echo "trainer still running (tmux acp): not extending"; exit 1; }
[ -f $RUN/latest.pt ] || { echo "no latest.pt in $RUN"; exit 1; }
rm -f $RUN/STOP
echo "extended to $END at $(date -u +%FT%TZ)" >> $RUN/launch_flags.txt
tmux new -d -s acp "env X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_ARM_CMD=1 ACP_DR2=1 ACP_CLEAN_HINDSIGHT=1 \
  DATA=$T/data/cfg/stage3v5_sets.json EXTRA='--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/init_from_s3_v2.pt' \
  bash $T/code/supervise.sh $RUN 36000 $END"
sleep 2; tmux ls
