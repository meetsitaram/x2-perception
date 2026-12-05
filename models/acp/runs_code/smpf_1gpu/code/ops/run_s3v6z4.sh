#!/usr/bin/env bash
# TEST RUN, NOT A ROBOT MODEL: s3_v6z4 = 4x4-focused test of the buffer-zone + strike / trip fine-tune (user, 2026-11-29: "Tonight our
# goal is to get that foot rising much ahead of the approaching 4x4 so we don't bump into it"; 4x4 focus test: "Go ahead").
# Goal robots: about 68 % on the 4x4 families (weight 12 each), 17 % on the stairs families (weight 3 each; the canary for the old
# freeze / stair damage), 15 % on the other 13 families (weight 1). Shorter stages via zone_ctrl.txt (stage 0 150 it, then >= 250 it,
# readings over 100 it). Same stages, weights, strike term and guards as s3_v6z.
# RULE AFTERWARDS: if the 4x4 numbers move (lift-off further from the face, toe higher at the face line, clean share up) without the
# stairs canary or the still share getting worse, the full-mix run restarts from 34,500 with the stage sizes that worked.
#     bash /mnt/filesystem-g4/tracks/acp/code/ops/run_s3v6z4.sh <FROM_CKPT> [ITERS_MORE=3000]
set -u
T=/mnt/filesystem-g4/tracks/acp; RUN=$T/runs/s3_v6z4
mkdir -p $RUN
[ -f $RUN/zone_ctrl.txt ] || echo "stage_it=250 win=100 stage0_it=150" > $RUN/zone_ctrl.txt
echo "TEST RUN (4x4 focus), not a robot model; see the header of code/ops/run_s3v6z4.sh" >> $RUN/launch_flags.txt
F4=ext_single_beams:12,ext_beam_fields:12,ext_beam_pile:12,ext_log_corridors:12,logs:12
FS=ext_stairs:3,stairs_up:3,stairs_down:3,ext_real_stairs:3,ext_nosed_stairs:3
RUN_NAME=s3_v6z4 EXPORT=${EXPORT:-1} ZENV="ACP_GOAL_FAM_W=$F4,$FS ${Z4ENV:-}" bash $T/code/ops/run_s3v6z.sh "$@"
tmux has-session -t =acp-zwatch 2>/dev/null || tmux new -d -s acp-zwatch "bash $T/code/ops/zone_stage_watch.sh $RUN"
