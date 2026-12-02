#!/usr/bin/env bash
# Eval loop on the 8-GPU node's CPUs (2026-11-30; the desktop cannot score eight runs). Run as uid 1001, HOME=/opt/acp_home:
#   tmux new -d -s acp-eval-g8 "bash /mnt/filesystem-g4/tracks/acp/code/ops/eval_g8.sh"
# Runs listed in $T/eval_g8/runs.txt. A run's export is scored when its iteration is a multiple of 1,000 or the first export at or
# after a zone-stage change (zone_state.json history). Per export, as the desktop pull did: apparatus 50 seeds, 306 extended_v5 routes,
# zone geometry / strikes / grades (zone_eval), and the strike-perturbed 4x4 log course at 0 / 100 ms. Results append to
# $T/eval_g8/<run>_progress.md (the desktop copies these into models/acp/). CPUs 128-191 only (trainers keep 0-127), at most
# MAXJ exports scored at once, nice 10.
set -u
T=/mnt/filesystem-g4/tracks/acp; K=$T/evalkit; E=$T/eval_g8; PY=$HOME/acp_env/bin/python; MAXJ=${MAXJ:-3}
mkdir -p $E
COMMON="EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=$K/assets/robot_description OMP_NUM_THREADS=1 ACP_ARM_MODE=swing CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable"
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
score() {   # run it
  local RUNN=$1 it=$2; local D=$T/eval/pair_${RUNN}_$it; local O=$E/$RUNN/$it; local OUT=$E/${RUNN}_progress.md
  mkdir -p $O; cd $K/repo
  X="taskset -c 128-191 nice -n 10 env $COMMON ACP_HANDOVER_DIR=$D"
  $X timeout 10800 $PY eval/harness.py --adapter acp:ACPHandover --apparatus ours --trials 50 --seed0 2000 --out $O/apparatus > $O/apparatus.log 2>&1
  $X PA_TERRAIN_DIR=$K/assets/extended_v5 ACPD_TYPES=$TYPES timeout 14400 $PY models/acp_depth/probe_routes_perfect.py --out $O/routes --levels 0-9 \
     --per-type 18 --seeds 1 --workers 8 --seed 5 --plan models/acp_depth/routes_plan_20261128.json > $O/routes.log 2>&1
  $X timeout 5400 $PY models/acp/zone_eval.py $O/routes/ladder --out $O/zone.json > $O/zone.log 2>&1
  { echo; echo "## $(date -u +%F_%T) $RUNN iteration $((10#$it)) (scored on the 8-GPU node)"; echo "- apparatus, 50 seeds: $(grep -h '^acp on ours' $O/apparatus.log | cut -c1-160)"
    echo; $PY models/acp_depth/route_table.py $K/assets/extended_v5 "s3_v2=$K/repo/models/acp_depth/runs/acp_v5_probe.log" "${RUNN}_$it=$O/routes.log"; } >> $OUT 2>&1
  for dl in 0 5; do
    SO=$O/strike_d$((dl * 20))
    $X ACPD_MODE=truth ACPD_DELAY_STEPS=$dl STRIKE_PERT=600,300,0.08,0.44 STRIKE_PERT_CLS=4x4 timeout 7200 $PY eval/ladder.py --adapter acp_depth:ACPDepth \
       --step 20 --tests acp_log_L2 --trials 12 --out $SO > $SO.log 2>&1
    $X timeout 3600 $PY models/acp/zone_eval.py $SO --out $SO.zone.json > $SO.zone.log 2>&1
    printf -- '- strike-perturbed 4x4 log, %d ms: %s | %s\n' $((dl * 20)) "$(grep -m1 '^acp_log_L2' $SO.log | cut -c1-160)" "$(tail -1 $SO.zone.log | grep -o 'strikes_per.*')" >> $OUT
  done
  echo "- zone geometry of the routes: $(tail -1 $O/zone.log | cut -c1-400)" >> $OUT
  rm -rf $O/routes/data $O/routes/ladder $O/strike_d*/ ; touch $O/SCORED; rm -f $O/RUNNING
}
while true; do
  for RUNN in $(cat $E/runs.txt 2>/dev/null); do
    R=$T/runs/$RUNN
    want=$(python3 - $R <<'PY'
import json, os, sys
r = sys.argv[1]; w = set()
try:
    for h in json.load(open(os.path.join(r, "zone_state.json"))).get("history", []):
        if "stage_to" in h:
            w.add(-(-int(h["it"]) // 500) * 500)
except Exception:
    pass
import glob
for p in glob.glob(os.path.join(r, "ckpt_*.pt")):
    it = int(os.path.basename(p)[5:11])
    if it % 1000 == 0:
        w.add(it)
print(" ".join("%06d" % x for x in sorted(w)))
PY
)
    for it in $want; do
      D=$T/eval/pair_${RUNN}_$it; O=$E/$RUNN/$it
      [ -f $D/DONE ] || continue
      { [ -f $O/SCORED ] || [ -f $O/RUNNING ]; } && continue
      [ $(ls $E/*/*/RUNNING 2>/dev/null | wc -l) -ge $MAXJ ] && continue
      mkdir -p $O; touch $O/RUNNING
      ( score $RUNN $it ) > $O/score.out 2>&1 &
    done
  done
  sleep 600
done
