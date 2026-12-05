#!/usr/bin/env bash
# gait2 (2026-12-03): B of the user A/B (A = fix31ol_1gpu, unit eval-fix31ol-watch). Copy of eval/out/fix31ol_watch/watch_fix31ol.sh for run gait2_1gpu (node acp2,
# shared FS): pairs pair_gait2_1gpu_<it>, candidates ~/acp_robot_candidates/gait2_<it>, outputs eval/out/gait2_<it>_routes, table eval/out/gait2_watch/table.txt.
# Same 161 routes, perfect maps, real foot, perturbation off, strict_clean.py and flat_gait.py as A; only the worker counts are lower (routes 6, strict 4)
# so A and B fit together under their unit memory caps (A 40 GB, B 28 GB; 91 GB PC).
# fix31ol (2026-12-03): copy of eval/out/fix31_watch/watch_fix31.sh for run gait2_1gpu (overlift restart from 31,000): pairs pair_gait2_1gpu_<it>,
# candidates ~/acp_robot_candidates/gait2_<it>, outputs eval/out/gait2_<it>_routes, table eval/out/gait2_watch/table.txt; plus the flat-floor gait
# measurement docs/findings/arms_flat_steps_20261203/flat_gait.py per checkpoint (stride / cadence / shoulder-pitch swing; measurement only).
# Desktop watcher smpf (2026-12-02, user: "get checkpoints to local and resume our regular evals - apparatus plus 300+ route motions we always do, may be every 1000 iterations"): as v4, run smpf_1gpu on node acp, pairs pair_gait2_1gpu_<it>, every 1000th checkpoint (plus 34,500 = the r9 start, once).
# User update: "do every 500 checkpoint on the 300 motion set" -> routes (plain) every 500th; apparatus, strike variants and ours_v2 every 1000th (+ 34,500).
# User 2026-12-02 (fix31): "skip the strike perturbation eval ... run evals with same settings we have for training - perturbation off" -> routes only (no strike pass).
# User 2026-12-02 (later): "Limit the evals to those only" -> official course dropped too; every 500th 4x4+stair routes, every 1000th also strike routes.
# User 2026-12-02: "Focus evals on 4x4s and stairs for now" -> routes = the 161 4x4 / stair routes of routes_plan_20261201 (routes_plan_20261202_4x4_stairs.json), every 500th; every 1000th also strike routes (same set) and the official ours_v2 (4x4 and stairs sections reported); our older apparatus (wedges, ramps) dropped for now.
# Desktop watcher v4 (2026-12-01): as v3, route plan models/acp_depth/routes_plan_20261201.json (skipped types gauntlet / stepping
# stones / loose debris removed, their slots given to held-out 4x4 and stair routes; user) and a stall guard (a route run whose log has
# not grown for 15 min is stopped by its PIDs; never pkill -f).
# Desktop watcher v3 (2026-12-01): as v2, plus (1) solid_prims frozen at the riser-clip build copy (eval/out/ours_v2_build/frozen_tools; git HEAD is refused by the new riser_reach gate) for every course (ACP_TOOLS_DIR),
# so scores stay comparable while the riser-clip fix is being written; (2) the official apparatus ours_v2 (fixed route, perfect maps,
# headline + stairs sections) with ours_v2's own frozen solid_prims (eval/out/ours_v2_build/env.sh).
# Desktop watcher v2 (2026-12-01). Per s3_ft1 checkpoint, four evals on perfect maps, current physics (solid, contact, foot ring, seen map):
#   apparatus 50 seeds | 306 routes (extended_v5, routes_plan_20261128.json) | both again with STRIKE_PERT=config (training's strike, config/sim_realism.yaml)
# The four take ~30 min; a checkpoint comes every ~31 min (250 its x 7.4 s). User: "the total eval time has to be done before we get the
# next checkpoint. if the evals take way more time, prioritize checkpoint at 500 intervals rather than at every 250 interval" ->
# never go back to a checkpoint older than the last one scored; among the new ones take the newest multiple of 500, else the newest.
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
A=$(bash agentic/scripts/node_addr.sh acp); SSH=(ssh -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20)
E=/mnt/filesystem-g4/tracks/acp/eval; W=eval/out/gait2_watch; T=$W/table.txt; LAST=$W/last_scored
PY="$HOME/Projects/gwbc-x2/.venv/bin/python"; TP=$HOME/Projects/terrain-park/terrains/extended_v5
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description
unset SIM_REALISM_OVERRIDE STRIKE_PERT
export ACP_TOOLS_DIR=$REPO/eval/out/ours_v2_build/frozen_tools SOLID_COURSE_CACHE=$REPO/eval/out/ft1_watch/solid_cache_v2tools
app() {  # $1 out dir, $2 label, extra env before
  for p in 2000:9 2009:9 2018:8 2026:8 2034:8 2042:8; do s0=${p%:*}; n=${p#*:}
    [ -f $1/perfect_$s0/results.json ] || timeout 5400 "$PY" eval/harness.py --adapter acp:ACPHandover --apparatus ours --trials $n \
       --seed0 $s0 --out $1/perfect_$s0 --label "$2" > $1/perfect_$s0.log 2>&1 &
  done; wait; date +%F_%T > $1/DONE
}
routes() {  # $1 out dir; stall guard: stop the run if its log has not grown for 15 min
  env CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable ACP_ARM_MODE=swing PA_TERRAIN_DIR=$TP ACPD_TYPES=$TYPES timeout 14400 "$PY" models/acp_depth/probe_routes_perfect.py \
     --out $1 --levels 0-9 --per-type 18 --seeds 1 --workers 6 --seed 5 --plan models/acp_depth/routes_plan_20261202_4x4_stairs.json > $1.log 2>&1 &
  local rp=$! last=-1 still=0
  while kill -0 $rp 2>/dev/null; do
    sleep 60; sz=$(stat -c %s $1.log 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then still=$((still + 1)); else still=0; last=$sz; fi
    if [ $still -ge 15 ]; then echo "$(date +%F_%T) stall guard: no progress 15 min, stopping $rp and its children" >> $1.log
      kill $(pgrep -P $(pgrep -P $rp | head -1) 2>/dev/null) $(pgrep -P $rp) $rp 2>/dev/null; break; fi
  done
  wait $rp && date +%F_%T > $1.DONE
}
appsum() { python3 - "$1" <<'PY'
import json,glob,sys
ok=n=0
for f in glob.glob(sys.argv[1]+"/perfect_*/results.json"):
    for t in json.load(open(f)): n+=1; ok+=bool(t.get("success"))
print(f"{ok}/{n}")
PY
}
# strict per-step clean (eval/strict_clean.py, 2026-12-02): on_top / tread_overhang / long_step (was giant) / overlift (swing sole > 10 cm above the obstacle or higher surface, added 2026-12-02 evening) from the saved trajectories
strictsum() { env CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable PA_TERRAIN_DIR=$TP timeout 3600 "$PY" eval/strict_clean.py $1 --workers 4 --quiet 2>/dev/null | tail -1; }
flatsum() { env CUDA_VISIBLE_DEVICES= MUJOCO_GL=disable PA_TERRAIN_DIR=$TP timeout 1800 "$PY" docs/findings/arms_flat_steps_20261203/flat_gait.py eval $1 $1.flat_gait.json > /dev/null 2>&1
  python3 - $1.flat_gait.json <<'FG'
import json, sys, numpy as np
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    print("flat gait n/a"); sys.exit()
f = [x for x in s if x.get("flat") and x.get("dyaw", 9) < 0.2 and x.get("v", 0) > 0.1]
if not f:
    print("flat gait none"); sys.exit()
a = lambda k: np.array([x[k] for x in f])
print("flat n %d stride %.3f m cadence %.2f /s arm swing %.3f rad sp_mean %.2f" % (len(f), np.median(a("stride")), np.median(1 / a("T")), np.median(a("sp_range")), np.median(a("sp_mean"))))
FG
}
routesum() { grep -a "^| \*\*all\*\*" <("$PY" models/acp_depth/route_table.py $TP "x=$1.log" 2>/dev/null) | cut -d'|' -f3 | xargs; }
while true; do
  last=$(cat $LAST 2>/dev/null || echo 31000)
  its=$("${SSH[@]}" $A "for d in $E/pair_gait2_1gpu_0*; do [ -f \$d/planner_attn.onnx ] && [ -f \$d/actor.npz ] && echo \${d##*_}; done" 2>/dev/null | sed 's/^0*//' | sort -n | awk -v l=$last '$1>l')
  [ -z "$its" ] && { sleep 120; continue; }
  pick=$(echo "$its" | awk '$1%500==0' | head -1); [ -z "$pick" ] && { sleep 300; continue; }
  I=$(printf %06d $pick); P=$HOME/acp_robot_candidates/gait2_$I; mkdir -p $P
  for f in actor.npz adapter_card.json meta.json obs_check.npz planner_attn.onnx; do
    scp -q -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes "$A:$E/pair_gait2_1gpu_$I/$f" $P/; done
  export ACP_HANDOVER_DIR=$P
  R=eval/out/gait2_${I}_routes; [ -f $R.DONE ] || routes $R
  if [ $((pick % 1000)) != 0 ] && [ $pick != 34500 ]; then echo "$pick  routes $(routesum $R) | $(strictsum $R) | $(flatsum $R)  ($(date +%H:%M))" >> $T; echo $pick > $LAST; continue; fi
  echo "$pick  4x4+stairs routes $(routesum $R) | $(strictsum $R) | $(flatsum $R)  ($(date +%H:%M))" >> $T
  echo $pick > $LAST
done
