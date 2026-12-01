#!/usr/bin/env bash
# Desktop side of the extended_v5 fine-tune (user, 2026-11-27: "run the evals on this node 5090 and keep the nebius rtx6000 for the
# training.. get periodic checkpoints to local. be mindful of storage disk usage on this machine").
# Every 10 minutes: pull each new exported pair of runs/s3_v5 from the node (actor.npz, planner ONNX, card; not the 24 MB tracker
# checkpoint) and the matching full checkpoint (only the newest is kept); score each pair (perfect maps, so ACP alone):
#   apparatus  50 seeds (2000-2049), as every ACP number so far (s3_v2 release: 2 / 2 on the quick check, docs/EVAL.md)
#   routes     306 extended_v5 routes, 18 per section (the same ones as the reference runs/acp_v5_probe.log, seed 5)
# and append a table to models/acp/s3v5_progress.md. Disk (user, 2026-11-27: "cleanup intermediate checkpoints and keep fetching
# latest"): only the newest full checkpoint is kept here, and a scored pair keeps its scores but drops its network files (the newest
# two pairs keep everything); nothing is deleted on the node, where every checkpoint stays. Memory and CPU: each scoring step runs
# in a capped scope with high CPU weight, one eval at a time (lock shared with run_waist_routes.sh), so the waist-cam student and the
# simulator cannot push the desktop out of memory.
#   systemd-run --user --unit acp-s3v5-eval --collect -p WorkingDirectory=<repo> bash models/acp/pull_eval_s3v5.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
RUNN=${RUN_NAME:-s3_v5}; L=$HOME/acp_$RUNN; mkdir -p $L/pairs $L/ckpts   # RUN_NAME=s3_v6 for the next run
N=$(python3 -c "import json;n=json.load(open('agentic/config/nodes.local.json'));print(n['ssh_user']+'@'+n['nodes']['acp'])")   # login and address only in the git-ignored config
SSH="ssh -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/Projects/gwbc-x2/.venv/bin/python; TP=$HOME/Projects/terrain-park/terrains/extended_v5
OUT=models/acp/${RUNN}_progress.md; R=models/acp_depth/runs
# sim realism gate (2026-11-30, gate item 4: solid objects everywhere, eval included): config/sim_realism.yaml must load before
# anything is scored; every course is audited where it is simulated (harness.solid_gate, also in zone_eval.py) and an eval step that
# exits 3 (refused) marks the pair REFUSED: no numbers from unaudited geometry go into the progress table.
"$PY" config/sim_realism.py check eval_harness || { echo "$(date +%F_%T) sim realism refused at start" >> $L/log; exit 3; }
refused() { [ "$1" -eq 3 ] || grep -qs "sim realism refused\|zone_eval refused" "$3" || return 1; touch $D/REFUSED; printf '%s REFUSED by the sim realism gate (%s): not scored\n' "$it" "$2" >> $OUT; }
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
COMMON="EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description OMP_NUM_THREADS=1 ACP_ARM_MODE=swing"
[ -f $OUT ] || printf "# ACP extended_v5 fine-tune (s3_v5), scored on the desktop\n\nReference before the fine-tune (s3_v2, released): routes in models/acp_depth/runs/acp_v5_probe.log (470 / 612 at 36 per section).\n" > $OUT
while [ ! -f $L/STOP ]; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$free" -lt 40 ] && echo "$(date +%F_%T) disk: only ${free} GB free (kept: newest checkpoint, scores)" >> $L/log
  for P in $(timeout 60 $SSH $N "ls -d $T/eval/pair_${RUNN}_* 2>/dev/null" | sort); do
    it=${P##*_}; D=$L/pairs/$it
    [ -f $D/SCORED ] && continue
    [ -f $D/REFUSED ] && continue
    timeout 60 $SSH $N "[ -f $P/DONE ]" || continue
    timeout 600 rsync -az --bwlimit=20000 --exclude 'tracker_ckpt_*.pt' --exclude '*.pt' -e "$SSH" $N:$P/ $D/ || continue
    if timeout 900 rsync -az --bwlimit=20000 -e "$SSH" $N:$T/runs/$RUNN/ckpt_$it.pt $L/ckpts/ 2>/dev/null; then   # newest checkpoint only
      for c in $(ls $L/ckpts/ckpt_*.pt | sort | head -n -1); do rm -f $c; done
    fi
    CAP="-p MemorySwapMax=0 -p CPUWeight=200 -p CPUQuota=800%"
    flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=8G $CAP env $COMMON ACP_HANDOVER_DIR=$D \
      timeout 10800 "$PY" eval/harness.py --adapter acp:ACPHandover --apparatus ours --trials 50 --seed0 2000 --out $D/apparatus > $D/apparatus.log 2>&1
    refused $? apparatus $D/apparatus.log && continue
    flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=18G $CAP env $COMMON ACP_HANDOVER_DIR=$D PA_TERRAIN_DIR=$TP ACPD_TYPES=$TYPES \
      "$PY" models/acp_depth/probe_routes_perfect.py --out $D/routes --levels 0-9 --per-type 18 --seeds 1 --workers 6 --seed 5 --plan models/acp_depth/routes_plan_20261128.json > $D/routes.log 2>&1
    refused $? routes $D/routes.log && continue
    # buffer-zone geometry of the route walks (user, 2026-11-29; models/acp/zone_eval.py), before the walks are deleted
    flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=6G $CAP env $COMMON OMP_NUM_THREADS=2 \
      timeout 5400 "$PY" models/acp/zone_eval.py $D/routes/ladder --out $D/zone.json > $D/zone.log 2>&1
    refused $? zone_eval $D/zone.log && continue
    # EXTRA test (user 2026-11-30, strike perturbation): the 4x4 log course with the eval's realistic strike consequence
    # (eval/strike_phys.py fit), true maps at 0 and 100 ms delay, 12 walks each; zone geometry / strikes / grades from zone_eval
    for dl in 0 5; do
      SO=$D/strike_d$((dl * 20))
      flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=6G $CAP env $COMMON ACP_HANDOVER_DIR=$D ACPD_MODE=truth ACPD_DELAY_STEPS=$dl \
        STRIKE_PERT=600,300,0.08,0.44 STRIKE_PERT_CLS=4x4 timeout 7200 "$PY" eval/ladder.py --adapter acp_depth:ACPDepth --step 20 \
        --tests acp_log_L2 --trials 12 --out $SO > $SO.log 2>&1
      flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=6G $CAP env $COMMON OMP_NUM_THREADS=2 \
        timeout 3600 "$PY" models/acp/zone_eval.py $SO --out $SO.zone.json > $SO.zone.log 2>&1
      refused $? "zone_eval strike" $SO.zone.log && continue 2
      printf '%s strike-perturbed 4x4 log, %d ms: %s | %s\n' "$it" $((dl * 20)) "$(grep -m1 '^acp_log_L2' $SO.log | cut -c1-160)" "$(tail -1 $SO.zone.log | grep -o 'strikes_per.*')" >> $OUT
    done
    rm -rf $D/routes/data $D/routes/ladder; touch $D/SCORED
    for old in $(ls -d $L/pairs/*/ | sort | head -n -2); do [ -f $old/SCORED ] && find $old -maxdepth 1 \( -name '*.npz' -o -name '*.onnx' -o -name '*.pt' \) -delete; done
    args="s3_v2=$R/acp_v5_probe.log"; for d in $(ls -d $L/pairs/*/ | sort); do [ -f $d/SCORED ] && args="$args ${RUNN}_$(basename $d)=$d/routes.log"; done
    { echo; echo "## $(date +%F_%T) $RUNN iteration $((10#$it))"; echo "- apparatus, 50 seeds: $(grep -h '^acp on ours' $D/apparatus.log | cut -c1-160)"
      echo; "$PY" models/acp_depth/route_table.py $TP $args; } >> $OUT
    du -sh $L >> $L/log
  done
  sleep 600
done
