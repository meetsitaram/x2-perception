#!/usr/bin/env bash
# Route check of every waist-cam student as it appears (user, 2026-11-27: "running evals at specific intervals ... and see
# improvements on the routes"): the student walks ACP on its own maps, with D435 noise, over 18 routes sampled from each of the
# 17 sections of extended_v5 (306 routes; the same ones every time, a subset of the 612 that ACP walked on perfect maps in
# runs/acp_v5_probe.log). Appends a table to runs/waist_progress.md after each. Stops when runs/STOP_ROUTES exists.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs; TP=$HOME/Projects/terrain-park/terrains/extended_v5
PY="$HOME/Projects/gwbc-x2/.venv/bin/python"
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
while [ ! -f $R/STOP_ROUTES ]; do
  for S in $(ls -d $R/fine_w* 2>/dev/null | sort -V); do
    n=$(basename $S)
    [ -f $S/student.pt ] && grep -q "^DONE" $S.train.log 2>/dev/null || continue
    [ -f $R/routes_$n.done ] && continue
    flock /tmp/x2_eval.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p CPUWeight=20 -p CPUQuota=800% env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PA_TERRAIN_DIR=$TP ACPD_TYPES=$TYPES ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=0 ACPD_CAM_ROLL=0 ACPD_MODE=student ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$(pwd)/$S/student.pt \
      "$PY" models/acp_depth/collect.py --out $R/routes_$n --levels 0-9 --per-type 18 --seeds 1 --workers 8 --seed 5 > $R/routes_$n.log 2>&1
    touch $R/routes_$n.done
    args="perfect_maps=$R/acp_v5_probe.log"; for d in $(ls $R/routes_fine_w*.done | sort -V); do k=$(basename $d .done); args="$args ${k#routes_}=$R/$k.log"; done
    { echo; echo "## $(date +%F_%T) after $n (routes ACP passes: perfect maps vs each waist-cam student, D435 noise on)"; "$PY" models/acp_depth/route_table.py $TP $args; grep -h "fine_w.* \(clean\|noisy\):" $R/run_waist*.log | cut -d' ' -f2- | sed 's/^/- apparatus, 50 seeds: /'; } >> $R/waist_progress.md
  done
  sleep 120
done
