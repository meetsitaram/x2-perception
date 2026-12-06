#!/usr/bin/env bash
# Open-riser DAgger round C_or (prepared 2026-12-05 ~5 pm PT; user ~4 pm PT: "Figure out what is needed for the student").
# NOT STARTED: the GPU job on acp2 needs the user's go (via the coordinator). ONE GPU job; check `nvidia-smi` shows no compute app.
#   Why: the robot bundle (student C_d + pair 36,000) fails the official open-riser stair 11 times in 150 apparatus trials (teacher 0-1);
#   the camera sees 18-25 % of the flight's pixels UNDER the tread boards on the approach (closed risers: 0 %), and C_d's data held 18
#   open-riser courses in 2,048 (real_stairs v9 only). Diagnosis: eval/out/open_riser_student_20261205/ and agentic/state/acp2.md.
#   collect data_or1 = DAgger with C_d (robot mode: D435 noise; the camera delay comes from flags_C.env), seed 61, teacher
#   pair_M_main_1gpu_036000 (checked on the first 3 summaries), the usual 14 families at PER=28 + extras, PLUS the new family
#   open_riser_stairs (models/acp_depth/open_riser/make_open_riser_stairs.py; 60 tiles, levels 0-8 used = 162 routes; realism gate
#   eval/out/open_riser_student_20261205/gate.json) with 120 courses; terrain dir = extended_v5 (symlinks) + the new family;
#   the apparatus courses are not terrain-park tiles and stay held out; exclude_C.json as before.
#   -> C_or: fine-tune from C_d/last_state.pt, 100 epochs on r1 + d1 + d2 + e1 + e2 + e3 + data_or1 twice (same train flags as the rounds)
#   -> post_pkg (CPU, background) -> students/C_or/checks.txt + PKG_DONE.
# Expected wall time: collect ~45 min, train ~30 min, package ~15 min (GPU ~1.3 h).
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_C; R=$T/runs/student_Cd_1gpu; RC=$T/runs/student_C_1gpu; NEW=C_or
cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_or.txt; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
set -a; source $K/flags_C.env; set +a
export PA_TERRAIN_DIR=$T/evalkit/assets/extended_v5_or
export ACPD_TYPES=$ACPD_TYPES,open_riser_stairs
TEACHER_FILE=$K/teacher_Cd.txt; WANT="pair_M_main_1gpu_036000, iteration 36000"
W_=${W:-13}; PER=28; LV=0-8; EPOCHS=100; SEED=61
EXTRA="single_beams:30,beam_fields:30,log_corridors:20,stairs:20,real_stairs:20,open_riser_stairs:92"
[ -f $R/round_$NEW.env ] && { . $R/round_$NEW.env; st "$NEW overrides: $(tr '\n' ' ' < $R/round_$NEW.env)"; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { st "GPU busy (a compute app runs); $NEW not started"; exit 1; }
[ -f $PA_TERRAIN_DIR/open_riser_stairs.json ] || { st "no open_riser_stairs in $PA_TERRAIN_DIR"; exit 1; }

collect() {  # out seed env...   (as run_rounds_v2.sh, with the teacher check)
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already done"; return 0; fi
  export ACP_HANDOVER_DIR=$(cat $TEACHER_FILE)
  st "collect $(basename $out) seed $seed per $PER extra $EXTRA types $ACPD_TYPES teacher $(basename $ACP_HANDOVER_DIR) $*"
  env "$@" nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type $PER --levels $LV --extra $EXTRA --seed $seed --workers $W_ > $out.log 2>&1 &
  local cp=$! checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 3 ]; then
        n=$(grep -l "$WANT" "${S[@]}" | wc -l); line=$(grep -ho "pair_[A-Za-z0-9_]*, iteration [0-9]*[^\"]\{0,40\}" "${S[0]}" | head -1)
        if [ $n = 3 ]; then st "TEACHER CHECK ok ($(basename $out)): 3/3 summaries load '$line'"; checked=1
        else st "TEACHER CHECK FAILED ($(basename $out)): $n/3 name '$WANT'; first says '$line'; stopping"; pkill -P $cp; kill $cp; sleep 5; pkill -f "collect.py --out $out"; exit 1; fi
      fi
    fi
  done
  wait $cp
  grep -q "^DONE" $out.log || { st "FAILED collect $(basename $out)"; exit 1; }
  echo "$ACP_HANDOVER_DIR" > $out.teacher
  st "$(basename $out): $(grep '^DONE' $out.log) ; failed courses $(grep -c ' fail:' $out.log); open-riser courses ok $(grep 'open_riser_stairs' $out.log | grep -c ' ok ')"
}
train() {  # out init epochs data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student_last.pt ]; then st "$(basename $out) already trained"; return 0; fi
  mkdir -p $out; st "train $(basename $out) from $init, $ep epochs on $*"
  $PYG models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep --lr 3e-4 --init $init --max-gb 80 \
    --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 > $out.train.log 2>&1 || { st "FAILED train $(basename $out)"; exit 1; }
  st "$(basename $out): $(tail -1 $out.train.log | cut -c1-160) | last $(tr -d '\n ' < $out/last.json | cut -c1-160)"
}

st "round $NEW: C_d -> $NEW (data_or1, seed $SEED, $EPOCHS epochs)"
collect $R/data_or1 $SEED ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$R/C_d/student_last.pt
D=($RC/data_r1/data $RC/data_d1/data $RC/data_d2/data $R/data_e1/data $R/data_e2/data $R/data_e3/data $R/data_or1/data $R/data_or1/data)
train $R/$NEW $R/C_d/last_state.pt $EPOCHS "${D[@]}"
st "$NEW: trained"
nice -n 10 bash $K/post_pkg.sh $R/$NEW $(cat $TEACHER_FILE) $T/students/$NEW > $T/students/$NEW.pkg.log 2>&1
st "post_pkg $NEW end: $(ls $T/students/$NEW/PKG_DONE 2>/dev/null || echo 'no PKG_DONE')"
st "$NEW DONE"
