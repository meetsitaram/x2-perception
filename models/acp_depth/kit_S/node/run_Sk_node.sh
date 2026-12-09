#!/usr/bin/env bash
# Student stairs round K on acp2, generic (2026-12-07 ~09:45 UTC, coordinator: acp2 idled 30-40 min per round waiting for the desktop
# NIST share): the NIST r3 routes are collected on acp2 in the same collect (kit_S/repo/eval/data/apparatus/ours_v4 + route_stu_*,
# canonical md5 check passes; ACPD_NIST_ROUTES = all 120 training routes, new seeds per round). Yields to slab19W on $R/YIELD_ACP2.
#   bash run_Sk_node.sh K        (needs $R/round<K>.pair "<it> <pair dir>" and $R/S<K-1>/{student.pt,last_state.pt})
set -uo pipefail
KR=$1; PR=${PREV:-$((KR - 1))}       # PREV=2: DAgger + init from S2 instead of S<K-1>
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_node$KR.txt; }
Y=$R/YIELD_ACP2
yield_now() { st "YIELD_ACP2 found ($1): round $KR stops here, acp2 GPU released"; touch $R/S$KR.YIELDED; exit 0; }
fail() { st "FAILED: $*"; echo "$*" > $R/S$KR.FAILED; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
set -a; source $K/flags_S_node.env; set +a
read PAIR_IT PAIR_DIR < $R/round${KR}.pair
[ -f $PAIR_DIR/actor.npz ] || fail "pair dir $PAIR_DIR"
export ACP_HANDOVER_DIR=$PAIR_DIR
EXTRA="stairs:18,nosed_stairs:17,real_stairs:18,home_stairs:15,blocks:45,single_beams:17,beam_fields:18,wedges:17,wedge_field:18,slopes:15,homes:15,street_front:15,tight_spots:15"
out=$R/data_s${KR}d
[ -f $Y ] && yield_now "before collect"
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  [ -e $out ] && mv $out $out.partial_$(date -u +%H%M%S) && mv $out.log $out.partial_$(date -u +%H%M%S).log   # a yielded partial is kept aside (not used), the collect is redone whole
  st "collect data_s${KR}d: DAgger S$PR, pair $(basename $PAIR_DIR), 16 workers"
  ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_NIST_ROUTES=$K/nist_routes_r1.json ACPD_STUDENT=$R/S$PR/student.pt nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type 0 \
    --levels 0-8 --extra $EXTRA --seed $((60 + 2 * KR)) --workers 16 > $out.log 2>&1 &
  cp=$!; checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ -f $Y ]; then pkill -f "collect.py --out $out"; sleep 10; pkill -9 -f "collect.py --out $out"; yield_now "during collect data_s${KR}d (partial, not used; a restart collects it again)"; fi
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 3 ]; then
        n=$(grep -l "ACP $(basename $PAIR_DIR), iteration $PAIR_IT" "${S[@]}" | grep -c .); line=$(grep -ho "ACP [A-Za-z0-9_]*, iteration [0-9]*" "${S[0]}" | head -1)
        if [ "$n" = 3 ]; then st "TEACHER CHECK ok: '$line'"; checked=1
        else st "TEACHER CHECK FAILED: '$line'"; pkill -f "collect.py --out $out"; fail "teacher check"; fi
      fi
    fi
  done
  wait $cp; grep -q "^DONE" $out.log || fail "collect: $(tail -2 $out.log | cut -c1-200)"
  st "data_s${KR}d: $(grep '^DONE' $out.log); failed courses $(grep -c ' fail:' $out.log)"
fi
O=$T/runs; D=($O/student_C_1gpu/data_r1/data $O/student_C_1gpu/data_d1/data $O/student_C_1gpu/data_d2/data $O/student_Cd_1gpu/data_e1/data
   $O/student_Cd_1gpu/data_e2/data $O/student_Cd_1gpu/data_e3/data)
for x in $R/data_s1r $(ls -d $R/data_s[0-9]*[dn] 2>/dev/null | sort -V); do [ -d $x/data ] && [ "$(ls $x/data | head -1)" ] && D+=($x/data); done
mkdir -p $R/S$KR; st "train S$KR from S$PR/last_state.pt on ${#D[@]} sets"
YIELD_FILE=$Y $PYG models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S$KR --epochs 100 --lr 3e-4 --init $R/S$PR/last_state.pt --max-gb 80 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S$KR.train.log 2>&1 \
  || fail "train: $(tail -3 $R/S$KR.train.log | cut -c1-200)"
echo "$PAIR_IT" > $R/S$KR/pair_it.txt
[ -f $R/S$KR/YIELDED ] && yield_now "during training: $(tr -d '\n ' < $R/S$KR/YIELDED | cut -c1-120) (S$KR/last_state.pt and student.pt of the best epoch so far kept)"
st "S$KR trained: $(tr -d '\n ' < $R/S$KR/best.json | cut -c1-240)"; touch $R/S$KR/TRAINED
