#!/usr/bin/env bash
# slab19R / slab19RN watcher (copy of node_p2w2.sh; usage node_R.sh RUN_NAME TAG). Was: P2w2 watcher on node acp (eval monitor 2026-12-08, coordinator: slab19P2w2_8gpu pairs 39,000, 39,250, ...). For each exported pair (DONE),
# newest first if a backlog builds: NIST r3 150 teacher (fixed first, same as node_run.sh / tea()), extended_v5 routes (node_routes.sh settings),
# wedge panel r1 (node_panel.sh). CPU only, nice 5 (ahead of the old-pair broad runs at nice 10). Status lines "w2 ..." in $O/STATUS.
set -uo pipefail
R=$HOME/x2p_eval; cd $R; NV=$R/eval/out/nist_v4_app_20261206; . $NV/tools/env.sh; cd $R
O=eval/out/p2_nist150; PS=/mnt/filesystem-g4/tracks/acp/eval
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable
NM=${1:?run}; TG=${2:?tag}
st() { echo "$(date -u +%FT%TZ) $TG $*" >> $O/STATUS; }
part() {
  local D=$O/$1_$3 V=""; mkdir -p $D; [ -f $D/part_$4/results.json ] && return 0
  [ $3 != fixed ] && V="APP_VARY=1"; [ $3 = padall ] && V="APP_VARY=1 APP_PAD=1 APP_PAD_EVERY=1"   # 2026-12-08: every pad trial pad-driven (was 10 of 50)
  env $V ACP_HANDOVER_DIR=$2 timeout 10800 nice -n 5 "$PY" eval/harness.py --adapter acp:ACPHandover --apparatus ours_v4 --trials $5 --seed0 $4 \
    --keep-traj all --out $D/part_$4 --label "$1 perfect maps ours_v4 $3 latch v1" > $D/part_$4.log 2>&1
}
merge() { python3 - $1 <<'MG'
import json, glob, os, sys
d = sys.argv[1]; fs = sorted(glob.glob(d + "/part_*/results.json"))
if len(fs) == 10:
    os.makedirs(d + "/run", exist_ok=True)
    json.dump([r for f in fs for r in json.load(open(f))], open(d + "/run/results.json", "w")); open(d + "/DONE", "w").write("10 parts\n")
else:
    open(d + "/FAILED", "w").write("%d of 10 parts\n" % len(fs))
MG
}
job() { [ -f $O/$1_$3/DONE ] && return 0; for s in 2000 2005 2010 2015 2020 2025 2030 2035 2040 2045; do part $1 $2 $3 $s 5 & done; wait; merge $O/$1_$3
  st "$1_$3 $(grep -h '' $O/$1_$3/DONE $O/$1_$3/FAILED 2>/dev/null) | $(python3 -c "import json;R=json.load(open('$O/$1_$3/run/results.json'));print(sum(r['headline_success'] for r in R),'/',len(R))" 2>/dev/null)"; }
TP=$HOME/Projects/terrain-park/terrains/extended_v5
TYPES=single_beams,beam_fields,beam_pile,log_corridors,blocks,wedges,wedge_field,stairs,nosed_stairs,real_stairs,stepping_stones,loose_debris,gauntlet,slopes,tight_spots,homes,street_front
routes() {  # outdir plan pair
  [ -f $1.DONE ] && return 0
  env -u ACP_HOLD_LATCH -u COURSE_SLOPE_GATE ACP_HANDOVER_DIR=$3 ACP_TOOLS_DIR=$R/eval/out/ours_v2_build/frozen_tools SOLID_COURSE_CACHE=$R/eval/out/ft1_watch/solid_cache_v2tools \
     ACP_ARM_MODE=swing PA_TERRAIN_DIR=$TP ACPD_TYPES=$TYPES timeout 14400 nice -n 5 "$PY" models/acp_depth/probe_routes_perfect.py \
     --out $1 --levels 0-9 --per-type 18 --seeds 1 --workers 6 --seed 5 --plan $2 > $1.log 2>&1 && date +%F_%T > $1.DONE
  "$PY" models/acp_depth/route_table.py $TP "x=$1.log" > $1.table.md 2>&1
  st "routes $(basename $1) $(grep -a '^| \*\*all' $1.table.md | cut -d'|' -f3 | xargs)"
}
ROUTES=off_0,off_1,off_2,offt_0,offt_1,offt_2,offt_3,offt_4,offt_5,we_1.45,we_1.60,we_1.83,we_2.00,we_2.20,ew_0.20,ew_0.45,ew_0.80,ew_1.05,ew_1.35,ew_1.65
WD=$R/models/acp/runs_code/slab19_1gpu/wedges_D; W=$R/$O/wedge; mkdir -p $W/panel $O/routes
panel() {
  local E=$W/wedge_$1; [ -f $W/panel/$1.md ] && return 0
  timeout 5400 nice -n 5 $PY $WD/wedge_eps.py --pair $2 --out $E --workers 8 --only $ROUTES > $E.eps.log 2>&1 \
    && timeout 3600 nice -n 5 $PY $WD/wedge_arcs.py --runs $E --tags $1 --out $W/panel/$1.png --md $W/panel/$1.md --workers 8 > $E.arcs.log 2>&1 \
    && st "panel $1 $(python3 $O/tools/panel_rows.py $W $1 | cut -d'|' -f3-5)" || st "panel $1 FAILED"
}
one() {  # it
  local n=$1 t=${TG}_$1 P=$PS/pair_${NM}_0$1
  st "$t start"
  job $t $P fixed
  (cd $R/eval && timeout 1800 nice -n 5 $PY $R/eval/out/p2_nist150/tools/sway_one.py "$t=$R/$O/${t}_fixed" >> $R/$O/sway_${TG}.txt 2>&1) && st "$t sway $(tail -1 $R/$O/sway_${TG}.txt | cut -c1-200)"
  job $t $P vary & routes $O/routes/${TG}_${n}_routes models/acp_depth/routes_plan_20261205_4x4_stairs_v2.json $P & wait
  job $t $P padall & routes $O/routes/${TG}_${n}_extra_routes models/acp_depth/routes_plan_20261205_extra_v2.json $P & wait
  panel ${TG}_${n} $P
  python3 $NV/tools/table.py $O > $O/table.txt 2>&1; python3 $O/tools/wedge_split.py $O $t >> $O/${TG}_summary.txt 2>&1
  st "$t ALL DONE: $(tail -1 $O/${TG}_summary.txt | cut -c1-200)"; echo $n >> $O/${TG}_scored.txt
}
st "watcher start pid $$"
for i in $(seq 1 576); do   # 48 h
  touch $O/${TG}_scored.txt
  pick=$(for d in $PS/pair_${NM}_0*; do [ -f $d/DONE ] && n=${d##*_0} && ! grep -qx "$n" $O/${TG}_scored.txt && echo $n; done 2>/dev/null | sort -n | tail -1)
  [ -n "$pick" ] && { one $pick; continue; }
  sleep 300
done
