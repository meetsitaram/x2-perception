#!/usr/bin/env bash
# Student stairs round 4 (from run_S3_node.sh; coordinator 2026-12-07 ~09:15 UTC; yields acp2 to slab19W on $R/YIELD_ACP2) on acp2's GPU (coordinator 2026-12-07 ~06:20 UTC: "run round 2 on acp2"; one GPU job per node).
# Started by the desktop driver kit_S/run_r4.sh / by hand in tmux "studS4" on acp2. Inputs written by the driver into $R:
#   round4.pair  (node pair dir of the slab19D_8gpu pair, iteration), S1/{student.pt,last_state.pt}, data_s1r/data, data_s1d/data.
# Steps: collect data_s4d (DAgger with S2, D435 noise, the round-1 tile mix without the NIST routes, 16 workers; the NIST r3 routes
# are collected on the desktop, where the NIST geometry stays, into $R/data_s4n/data, marker data_s4n.DONE) -> train S4 from
# S3/last_state.pt on the full old sets (r1 d1 d2 e1 e2 e3) + s1r + s1d + s2d + s2n + s3d + s3n + s4d + s4n, same flags as round 1 -> $R/S4/TRAINED.
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_node4.txt; }
Y=$R/YIELD_ACP2
yield_now() { st "YIELD_ACP2 found ($1): round 4 stops here, acp2 GPU released"; touch $R/S4.YIELDED; exit 0; }
fail() { st "FAILED: $*"; echo "$*" > $R/S4.FAILED; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
set -a; source $K/flags_S_node.env; set +a
read PAIR_IT PAIR_DIR < $R/round4.pair
[ -f $PAIR_DIR/actor.npz ] || fail "pair dir $PAIR_DIR"
export ACP_HANDOVER_DIR=$PAIR_DIR
EXTRA="stairs:18,nosed_stairs:17,real_stairs:18,home_stairs:15,blocks:45,single_beams:17,beam_fields:18,wedges:17,wedge_field:18,slopes:15,homes:15,street_front:15,tight_spots:15"
out=$R/data_s4d
[ -f $Y ] && yield_now "before collect"
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  [ -e $out ] && mv $out $out.partial_$(date -u +%H%M%S) && mv $out.log $out.partial_$(date -u +%H%M%S).log   # a yielded partial is kept aside (not used), the collect is redone whole
  st "collect data_s4d: DAgger S3, pair $(basename $PAIR_DIR), 16 workers"
  ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$R/S3/student.pt nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type 0 \
    --levels 0-8 --extra $EXTRA --seed 68 --workers 16 > $out.log 2>&1 &
  cp=$!; checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ -f $Y ]; then pkill -f "collect.py --out $out"; sleep 10; pkill -9 -f "collect.py --out $out"; yield_now "during collect data_s4d (partial, not used; a restart collects it again)"; fi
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
  st "data_s4d: $(grep '^DONE' $out.log); failed courses $(grep -c ' fail:' $out.log)"
fi
st "waiting for the desktop NIST part (data_s4n.DONE)"
until [ -f $R/data_s4n.DONE ]; do [ -f $Y ] && yield_now "waiting for data_s4n"; sleep 30; done
st "data_s4n: $(ls $R/data_s4n/data | grep -c npz) episodes"
O=$T/runs; D=($O/student_C_1gpu/data_r1/data $O/student_C_1gpu/data_d1/data $O/student_C_1gpu/data_d2/data $O/student_Cd_1gpu/data_e1/data
   $O/student_Cd_1gpu/data_e2/data $O/student_Cd_1gpu/data_e3/data $R/data_s1r/data $R/data_s1d/data $R/data_s2d/data $R/data_s2n/data $R/data_s3d/data $R/data_s3n/data $R/data_s4d/data $R/data_s4n/data)
mkdir -p $R/S4; st "train S4 from S3/last_state.pt on ${#D[@]} sets"
YIELD_FILE=$Y $PYG models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S4 --epochs 100 --lr 3e-4 --init $R/S3/last_state.pt --max-gb 80 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S4.train.log 2>&1 \
  || fail "train: $(tail -3 $R/S4.train.log | cut -c1-200)"
echo "$PAIR_IT" > $R/S4/pair_it.txt
[ -f $R/S4/YIELDED ] && yield_now "during training: $(tr -d '\n ' < $R/S4/YIELDED | cut -c1-120) (S4/last_state.pt and student.pt of the best epoch so far kept)"
st "S4 trained: $(tr -d '\n ' < $R/S4/best.json | cut -c1-240)"; touch $R/S4/TRAINED
