#!/usr/bin/env bash
# slab19W desktop scorer loop (unit slab19WP-scorer; 2026-12-07). Every 10 min, for each DONE pair eval/pair_slab19WP_1gpu_<it> on acp2:
#  1. pull -> ~/acp_robot_candidates/slab19WP_<it> (actor.npz + planner onnx; the harness pair dir)
#  2. broad eval as D (broad_D.sh, tag W<it>, shared CPU eval lock) + arcs -> eval/out/slab19D/compare_W_<it>.md beside D 36,000
#  3. wedge panel (under the CPU eval lock): wedge_eps.py on the 20 valid wedge routes (official section with / without its in-place turns,
#     rows west->east / east->west) -> wedge_arcs.py -> eval/out/slab19WP/panel/W<it>.{md,png,json}; one row in eval/out/slab19WP/wedge_table.md
#     (baseline rows D 36,000 / M 35,500 from the same routes)
#  4. full NIST r3 table (ours_v4, 150 trials, teacher maps, tools/run.sh tea() protocol) on 37,000, 38,000 and the best panel pair
#     (most turn routes completed, then the shortest median turn-section time), + the same pair in robot mode with the newest trained
#     student (fixed variant, 50 trials, tools/run.sh stu() protocol) -> eval/out/slab19WP/nist150/; wedge_arcs + failure context on them.
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; OW=$REPO/eval/out/slab19WP; mkdir -p $O $OD/arcs $OW/panel $OW/nist150
PY=$HOME/Projects/gwbc-x2/.venv/bin/python; WD=$REPO/models/acp/runs_code/slab19_1gpu/wedges_D
ROUTES=off_0,off_1,off_2,offt_0,offt_1,offt_2,offt_3,offt_4,offt_5,we_1.45,we_1.60,we_1.83,we_2.00,we_2.20,ew_0.20,ew_0.45,ew_0.80,ew_1.05,ew_1.35,ew_1.65
NV=$REPO/eval/out/nist_v4_app_20261206
log() { echo "$(date -u +%FT%TZ) loopWP $*" >> $OW/scorer_W.log; }
lock() { exec 9>>$REPO/eval/out/cpu_eval.lock; flock 9; }
unlock() { flock -u 9; exec 9>&-; }
panel() {  # tag pairdir
  local t=$1 P=$2 E=$OW/wedge_$1
  export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
  timeout 5400 nice -n 10 $PY $WD/wedge_eps.py --pair $P --out $E --workers 8 --only $ROUTES > $E.eps.log 2>&1 || return 1
  timeout 3600 nice -n 10 $PY $WD/wedge_arcs.py --runs $E --tags $t --out $OW/panel/$t.png --md $OW/panel/$t.md --workers 8 > $E.arcs.log 2>&1 || return 1
  $PY - $E $t >> $OW/wedge_table.md <<'PYEOF'
import glob, json, sys, statistics
E, t = sys.argv[1], sys.argv[2]
r = [json.load(open(f)) for f in sorted(glob.glob(E + "/jobs/*.json"))]
ok = lambda d: d["waypoints_reached"] == d["of"]   # noqa: E731
tu = [d for d in r if d["route"].startswith("offt_")]
st = [d for d in r if not d["route"].startswith("offt_") and d["route"][:3] in ("off", "we_", "ew_")]
tt = [d["sim_s"] for d in tu if ok(d)]
S = json.load(open(E.replace("/wedge_", "/panel/") + ".json"))[t]
b = S.get("bumps_per_ep", {})
print("| %s | %d/%d | %s | %d/%d | %s | %s | %s |" % (t, sum(ok(d) for d in tu), len(tu), round(statistics.median(tt), 1) if tt else "-",
      sum(ok(d) for d in st), len(st), round(b.get("back/swing", 0) + b.get("side/swing", 0), 2), round(b.get("back/stance", 0) + b.get("side/stance", 0), 2),
      S.get("bumps_per_turn_s", {})))
PYEOF
}
[ -f $OW/wedge_table.md ] || printf '# slab19W wedge panel (wedge_eps.py routes %s; det, perfect maps)\n\n| pair | turn routes complete | median turn-section s | other routes complete | face bumps / ep swing | stance | bumps per turn-second |\n|---|---|---|---|---|---|---|\n' "$ROUTES" > $OW/wedge_table.md
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15"; SRC=/mnt/filesystem-g4/tracks/acp/eval
  for d in $(timeout 60 $SSH $A "for d in $SRC/pair_slab19WP_1gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null); do
    n=$((10#${d##*_})); t=$HOME/acp_robot_candidates/slab19WP_$n; [ -f $t/DONE ] && continue
    timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/$d/ $t/ >> $OW/scorer_W.log 2>&1 || log "pull $d failed"
  done
  # baselines once
  for b in D36000:slab19D_36000 M35500:M_main_035500; do
    grep -q "^| ${b%%:*} |" $OW/wedge_table.md || { lock; panel ${b%%:*} $HOME/acp_robot_candidates/${b#*:} || log "panel ${b%%:*} FAILED"; unlock; }
  done
  for P in $(ls -d $HOME/acp_robot_candidates/slab19WP_[0-9]* 2>/dev/null | sort -t_ -k2 -n); do
    [ -f $P/DONE ] || continue; n=${P##*_}
    if [ ! -f $O/BROADD_DONE_W$n ] && [ ! -f $O/BROADD_FAILED_W$n ]; then
      log "scoring W $n"; BROAD_CAPPED=1 bash $S/broad_D.sh $P $O W$n ${BROAD_WORKERS:-8} || { log "broad W $n FAILED"; touch $O/BROADD_FAILED_W$n; }
      bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $O W$n "W $n" $OD/arcs/arcs_W_$n.png >> $OW/scorer_W.log 2>&1 || log "arcs W $n FAILED"
    fi
    if [ -f $O/BROADD_DONE_W$n ] && [ ! -f $OD/compare_W_$n.md ]; then
      $PY $S/report_D.py $OD/compare_W_$n.md "slab19W at $n beside slab19D_8gpu 36,000 (its start; families a-e, det + noisy)" "D 36000=$O/D36000" "W $n (wedge rule + wedge turns)=$O/W$n" >> $OW/scorer_W.log 2>&1
    fi
    grep -q "^| W$n |" $OW/wedge_table.md || { lock; panel W$n $P || log "panel W $n FAILED"; unlock; log "panel W $n done"; }
  done
  # full NIST tables: 37,000, 38,000 and the best panel pair
  BEST=$(grep "^| W" $OW/wedge_table.md | awk -F'|' '{split($3,a,"/"); m=($4 ~ /-/)?999:$4+0; print a[1]+0, -m, $2}' | sort -k1,1n -k2,2n | tail -1 | awk '{print $3}' | tr -d ' W')
  echo "$BEST" > $OW/BEST_PANEL
  for n in 37000 38000 $BEST; do
    P=$HOME/acp_robot_candidates/slab19WP_$n; [ -n "$n" ] && [ -f $P/DONE ] || continue
    [ -f $OW/nist150/W$n.STAGE_DONE ] && continue
    log "NIST 150 W $n start"; lock
    ( . $NV/tools/env.sh; cd $REPO; O=eval/out/slab19WP/nist150; source <(awk '/^merge\(\)/,/^}$/' $NV/tools/run.sh; awk '/^tea\(\)/,/^}$/' $NV/tools/run.sh; awk '/^stu\(\)/,/^}$/' $NV/tools/run.sh)
      export O PY REPO
      systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 bash -c "$(declare -f tea merge); O=$O PY=$PY tea W$n $P" > /dev/null 2>&1
      SN=$(ls -d $HOME/acp_local/student_S/S[0-9]*/ 2>/dev/null | while read s; do [ -f $s/TRAINED ] && echo $s; done | sort -V | tail -1)
      if [ -n "$SN" ]; then
        STU_ENV="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=${SN}student.pt ACP_HANDOVER_DIR=$P"
        echo "W$n robot mode with ${SN}student.pt" > $O/W${n}_robot.STUDENT
        systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 bash -c "$(declare -f stu merge); O=$O PY=$PY REPO=$REPO STU_ENV='$STU_ENV' stu W${n}_robot student fixed" > /dev/null 2>&1
      fi
      python3 $NV/tools/table.py $O > $O/table.txt 2>&1 )
    unlock; touch $OW/nist150/W$n.STAGE_DONE; log "NIST 150 W $n end"
    $PY $WD/wedge_arcs.py --runs $OW/nist150/W${n}_fixed,$OW/nist150/W${n}_vary,$OW/nist150/W${n}_pad --tags W${n}_app,W${n}_app,W${n}_app \
      --out $OW/nist150/W${n}_arcs.png --md $OW/nist150/W${n}_arcs.md --workers 8 >> $OW/scorer_W.log 2>&1 || log "arcs 150 W $n FAILED"
    $PY $OW/tools/turn_rate.py $OW/nist150 W$n > $OW/nist150/W${n}_turns.txt 2>&1 || true
  done
  echo "$(date -u +%FT%TZ) last pair $(ls -d $HOME/acp_robot_candidates/slab19WP_[0-9]* 2>/dev/null | sed 's/.*_//' | sort -n | tail -1); best panel $BEST" > $OW/STATUS
  sleep 600
done
