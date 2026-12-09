#!/usr/bin/env bash
# Student S5 on node acp's GPU (coordinator 2026-12-07 ~16:20 PT): S4's recipe (run_S4_node.sh) with teacher pair slab19P2b_8gpu 38,500,
# DAgger with S4/student.pt, warm start S4/last_state.pt, same camera / noise / delay / flags / epochs; data = S4's 14 sets + data_s5p.
# Mix change (coordinator 2026-12-07 ~16:00 PT, fair share): wedges 17->30, wedge_field 18->30, slopes 15->25, NIST wedges 20->40,
# + 40 NIST ramp-station routes (B1/B2-like turn in place, kit_S/s5/nist_routes_s5.py); stairs / blocks / homes etc. as S4.
# NIST routes collected here in the same collect (as run_Sk_node.sh), not on the desktop. Python = ~/acp_env (node acp).
#   SMOKE=1 bash run_S5P_node.sh  -> 3 NIST routes only into data_s5p_smoke
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PY=$HOME/acp_env/bin/python; PYC=${PYC:-$HOME/acpd_cpu/bin/python}   # collect: acpd_cpu (the eval agent's harness env; acp_env's MuJoCo fails spec.compile on ours_v4)
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_node5P.txt; }
fail() { st "FAILED: $*"; echo "$*" > $R/S5.FAILED; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
set -a; source $K/flags_S5_acp.env; set +a
read PAIR_IT PAIR_DIR < $R/round5P.pair
[ -f $PAIR_DIR/actor.npz ] || fail "pair dir $PAIR_DIR"
export ACP_HANDOVER_DIR=$PAIR_DIR
EXTRA="stairs:18,nosed_stairs:17,real_stairs:18,home_stairs:15,blocks:45,single_beams:17,beam_fields:18,wedges:30,wedge_field:30,slopes:25,homes:15,street_front:15,tight_spots:15"
NR=$K/nist_routes_s5.json; out=$R/data_s5p
if [ "${SMOKE:-0}" = 1 ]; then
  out=$R/data_s5p_smoke; EXTRA=""; NR=$K/smoke_s5.json; export ACPD_TYPES=stairs
fi
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  [ -e $out ] && mv $out $R/_trash/$(basename $out).partial_$(date -u +%H%M%S)
  st "collect $(basename $out): DAgger S4, pair $(basename $PAIR_DIR), 16 workers, nice 15"
  ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_NIST_ROUTES=$NR ACPD_STUDENT=$R/S4/student.pt nice -n 15 $PYC models/acp_depth/collect.py --out $out --per-type 0 \
    --levels 0-8 ${EXTRA:+--extra $EXTRA} --seed 72 --workers 16 > $out.log 2>&1 &
  cp=$!; checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json $out/nist/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 1 ]; then
        line=$(grep -ho "ACP [A-Za-z0-9_]*, iteration [0-9]*" "${S[0]}" | head -1)
        if [ "$line" = "ACP $(basename $PAIR_DIR), iteration $PAIR_IT" ]; then st "TEACHER CHECK ok: '$line'"; checked=1
        else st "TEACHER CHECK FAILED: '$line'"; pkill -f "collect.py --out $out"; fail "teacher check"; fi
      fi
    fi
  done
  wait $cp; grep -q "^DONE" $out.log || fail "collect: $(tail -2 $out.log | cut -c1-200)"
  st "$(basename $out): $(grep '^DONE' $out.log); failed courses $(grep -c ' fail:' $out.log)"; [ $(grep -c ' fail:' $out.log) -gt 10 ] && fail "more than 10 courses failed"
  touch $out.DONE
fi
[ "${SMOKE:-0}" = 1 ] && { st "SMOKE done"; exit 0; }
O=$T/runs; D=($O/student_C_1gpu/data_r1/data $O/student_C_1gpu/data_d1/data $O/student_C_1gpu/data_d2/data $O/student_Cd_1gpu/data_e1/data
   $O/student_Cd_1gpu/data_e2/data $O/student_Cd_1gpu/data_e3/data $R/data_s1r/data $R/data_s1d/data $R/data_s2d/data $R/data_s2n/data $R/data_s3d/data $R/data_s3n/data $R/data_s4d/data $R/data_s4n/data $R/data_s5p/data)
mkdir -p $R/S5; st "train S5 from S4/last_state.pt on ${#D[@]} sets"
nice -n 5 $PY models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S5 --epochs 100 --lr 3e-4 --init $R/S4/last_state.pt --max-gb 80 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S5.train.log 2>&1 \
  || fail "train: $(tail -3 $R/S5.train.log | cut -c1-200)"
echo "$PAIR_IT" > $R/S5/pair_it.txt
st "S5 trained: $(tr -d '\n ' < $R/S5/best.json | cut -c1-240)"; touch $R/S5/TRAINED
