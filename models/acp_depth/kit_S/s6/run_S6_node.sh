#!/usr/bin/env bash
# Student S6 on node acp's GPU (coordinator 2026-12-08 ~04:15 PT): the S5 recipe (s5/run_S5P_node.sh) with the new teacher pair
# slab19R_8gpu 36,750 (pair_slab19R_8gpu_036750; raw planner, as S4/S5 deploy). DAgger with S5/student.pt, warm start S5/last_state.pt,
# same camera / noise / delay / flags / epochs / mix (S5's EXTRA + nist_routes_s5.json); data = S5's 15 sets + data_s6r. Seed 73.
# Differences from S5: nice 10 (not 15; node acp's CPU is shared with the eval agent's runs and the deadline is the competition);
# a progress line (courses done / total, episodes, ETA) every minute in status_node6R.txt.
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PY=$HOME/acp_env/bin/python; PYC=${PYC:-$HOME/acpd_cpu/bin/python}
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_node6R.txt; }
fail() { st "FAILED: $*"; echo "$*" > $R/S6.FAILED; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
set -a; source $K/flags_S5_acp.env; set +a
read PAIR_IT PAIR_DIR < $R/round6R.pair
[ -f $PAIR_DIR/actor.npz ] || fail "pair dir $PAIR_DIR"
[ -f $R/S5/student.pt ] && [ -f $R/S5/last_state.pt ] || fail "S5 student / state missing"
export ACP_HANDOVER_DIR=$PAIR_DIR
EXTRA="stairs:18,nosed_stairs:17,real_stairs:18,home_stairs:15,blocks:45,single_beams:17,beam_fields:18,wedges:30,wedge_field:30,slopes:25,homes:15,street_front:15,tight_spots:15"
NR=$K/nist_routes_s5.json; out=$R/data_s6r; NW=${NW:-16}
if [ "${SMOKE:-0}" = 1 ]; then out=$R/data_s6r_smoke; EXTRA=""; NR=$K/smoke_s5.json; export ACPD_TYPES=stairs; fi
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  [ -e $out ] && { mkdir -p $R/_trash; mv $out $R/_trash/$(basename $out).partial_$(date -u +%H%M%S); }
  st "collect $(basename $out): DAgger S5, pair $(basename $PAIR_DIR), $NW workers, nice 10"
  ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_NIST_ROUTES=$NR ACPD_STUDENT=$R/S5/student.pt nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type 0 \
    --levels 0-8 ${EXTRA:+--extra $EXTRA} --seed 73 --workers $NW > $out.log 2>&1 &
  cp=$!; checked=0; t0=$(date +%s); last=0
  while kill -0 $cp 2>/dev/null; do
    sleep 20
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json $out/nist/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 1 ]; then
        line=$(grep -ho "ACP [A-Za-z0-9_]*, iteration [0-9]*" "${S[0]}" | head -1)
        if [ "$line" = "ACP $(basename $PAIR_DIR), iteration $PAIR_IT" ]; then st "TEACHER CHECK ok: '$line'"; checked=1
        else st "TEACHER CHECK FAILED: '$line'"; pkill -f "collect.py --out $out"; fail "teacher check"; fi
      fi
    fi
    now=$(date +%s)
    if [ $((now - last)) -ge 60 ]; then last=$now
      tot=$(grep -om1 "^[0-9]* courses" $out.log | cut -d' ' -f1); n=$(grep -o "^\[[0-9]*/" $out.log | tail -1 | tr -d '[/'); n=${n:-0}
      ep=$(ls $out/data 2>/dev/null | wc -l); el=$(( (now - t0) / 60 )); eta="?"
      [ "$n" -gt 0 ] 2>/dev/null && [ -n "$tot" ] && eta="$(( el * (tot - n) / n )) min (~$(TZ=America/Los_Angeles date -d "+$(( el * (tot - n) / n )) min" +%H:%M) PT)"
      st "PROGRESS collect: courses $n/${tot:-?}, episode files $ep, elapsed $el min, ETA $eta, fails $(grep -c ' fail:' $out.log)"
    fi
  done
  wait $cp; grep -q "^DONE" $out.log || fail "collect: $(tail -2 $out.log | cut -c1-200)"
  st "$(basename $out): $(grep '^DONE' $out.log); failed courses $(grep -c ' fail:' $out.log)"; [ $(grep -c ' fail:' $out.log) -gt 40 ] && fail "more than 40 courses failed"
  touch $out.DONE
fi
[ "${SMOKE:-0}" = 1 ] && { st "SMOKE done"; exit 0; }
O=$T/runs; D=($O/student_C_1gpu/data_r1/data $O/student_C_1gpu/data_d1/data $O/student_C_1gpu/data_d2/data $O/student_Cd_1gpu/data_e1/data
   $O/student_Cd_1gpu/data_e2/data $O/student_Cd_1gpu/data_e3/data $R/data_s1r/data $R/data_s1d/data $R/data_s2d/data $R/data_s2n/data $R/data_s3d/data $R/data_s3n/data $R/data_s4d/data $R/data_s4n/data $R/data_s5p/data $R/data_s6r/data)
mkdir -p $R/S6; st "train S6 from S5/last_state.pt on ${#D[@]} sets (100 epochs; S5 took 62 min)"
nice -n 5 $PY models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S6 --epochs 100 --lr 3e-4 --init $R/S5/last_state.pt --max-gb 80 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S6.train.log 2>&1 &
tp=$!; t0=$(date +%s)
while kill -0 $tp 2>/dev/null; do sleep 60
  ep=$(grep -oiE "epoch[ =:]*[0-9]+" $R/S6.train.log | tail -1 | grep -oE "[0-9]+$"); el=$(( ($(date +%s) - t0) / 60 ))
  st "PROGRESS train: epoch ${ep:-?}/100, elapsed $el min$( [ -n "$ep" ] && [ "$ep" -gt 0 ] && echo ", ETA $(( el * (100 - ep) / ep )) min")"
done
wait $tp || fail "train: $(tail -3 $R/S6.train.log | cut -c1-200)"
[ -f $R/S6/student.pt ] || fail "train: no student.pt"
echo "$PAIR_IT" > $R/S6/pair_it.txt
st "S6 trained: $(tr -d '\n ' < $R/S6/best.json | cut -c1-240)"; touch $R/S6/TRAINED
