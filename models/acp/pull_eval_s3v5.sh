#!/usr/bin/env bash
# Desktop side of the extended_v5 fine-tune (user, 2026-11-27: "run the evals on this node 5090 and keep the nebius rtx6000 for the
# training.. get periodic checkpoints to local. be mindful of storage disk usage on this machine").
# Every 10 minutes: pull each new exported pair of runs/s3_v5 from the node (actor.npz, planner ONNX, card; not the 24 MB tracker
# checkpoint), and every 1,000th full checkpoint; score each pair (perfect maps, so ACP alone):
#   apparatus  50 seeds (2000-2049), as every ACP number so far (s3_v2 release: 2 / 2 on the quick check, docs/EVAL.md)
#   routes     306 extended_v5 routes, 18 per section (the same ones as the reference runs/acp_v5_probe.log, seed 5)
# and append a table to models/acp/s3v5_progress.md. Stops copying when the disk has under 100 GB free; never deletes on the node.
#   systemd-run --user --unit acp-s3v5-eval --collect -p WorkingDirectory=<repo> bash models/acp/pull_eval_s3v5.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
L=$HOME/acp_s3v5; mkdir -p $L/pairs $L/ckpts
N=robogym@$(python3 -c "import json;print(json.load(open('agentic/config/nodes.local.json'))['nodes']['acp'])")
SSH="ssh -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/Projects/gwbc-x2/.venv/bin/python; TP=$HOME/Projects/terrain-park/terrains/extended_v5
OUT=models/acp/s3v5_progress.md; R=models/acp_depth/runs
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
COMMON="EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description OMP_NUM_THREADS=1 ACP_ARM_MODE=swing"
[ -f $OUT ] || printf "# ACP extended_v5 fine-tune (s3_v5), scored on the desktop\n\nReference before the fine-tune (s3_v2, released): routes in models/acp_depth/runs/acp_v5_probe.log (470 / 612 at 36 per section).\n" > $OUT
while [ ! -f $L/STOP ]; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 100 ]; then echo "$(date +%F_%T) disk: ${free} GB free, not copying" >> $L/log; sleep 600; continue; fi
  for P in $(timeout 60 $SSH $N "ls -d $T/eval/pair_s3_v5_* 2>/dev/null" | sort); do
    it=${P##*_}; D=$L/pairs/$it
    [ -f $D/SCORED ] && continue
    timeout 60 $SSH $N "[ -f $P/DONE ]" || continue
    timeout 600 rsync -az --bwlimit=20000 --exclude 'tracker_ckpt_*.pt' --exclude '*.pt' -e "$SSH" $N:$P/ $D/ || continue
    if [ $((10#$it % 1000)) -eq 0 ] && [ ! -f $L/ckpts/ckpt_$it.pt ]; then
      timeout 900 rsync -az --bwlimit=20000 -e "$SSH" $N:$T/runs/s3_v5/ckpt_$it.pt $L/ckpts/ 2>/dev/null
    fi
    systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p CPUQuota=600% env $COMMON ACP_HANDOVER_DIR=$D \
      timeout 10800 "$PY" eval/harness.py --adapter acp:ACPHandover --apparatus ours --trials 50 --seed0 2000 --out $D/apparatus > $D/apparatus.log 2>&1
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p CPUQuota=600% env $COMMON ACP_HANDOVER_DIR=$D PA_TERRAIN_DIR=$TP ACPD_TYPES=$TYPES \
      "$PY" models/acp_depth/probe_routes_perfect.py --out $D/routes --levels 0-9 --per-type 18 --seeds 1 --workers 6 --seed 5 > $D/routes.log 2>&1
    rm -rf $D/routes/data $D/routes/ladder; touch $D/SCORED
    args="s3_v2=$R/acp_v5_probe.log"; for d in $(ls -d $L/pairs/*/ | sort); do [ -f $d/SCORED ] && args="$args s3_v5_$(basename $d)=$d/routes.log"; done
    { echo; echo "## $(date +%F_%T) s3_v5 iteration $((10#$it))"; echo "- apparatus, 50 seeds: $(grep -h '^acp on ours' $D/apparatus.log | cut -c1-160)"
      echo; "$PY" models/acp_depth/route_table.py $TP $args; } >> $OUT
    du -sh $L >> $L/log
  done
  sleep 600
done
