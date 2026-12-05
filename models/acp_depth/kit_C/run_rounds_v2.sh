#!/usr/bin/env bash
# v2 (2026-12-05 05:05 UTC: rounds already trained are skipped, so the driver can be restarted between rounds)
# Further DAgger rounds after chain C_d (2026-12-05 UTC; user 2026-12-05 ~12:15 am PT: "get the student fine tune to do good close to
# the perfect map results"). Waits for chain C_d to finish (status.txt "DONE"), then runs rounds one after another, ONE GPU job at a time:
#   round k (student S_prev -> S_new): collect data_e<k> = DAgger with S_prev/student_last.pt, D435 noise, seed 43+k, same teacher
#   (pair_M_main_1gpu_036000, checked on the first 3 summaries); fine-tune S_new from S_prev/last_state.pt, EPOCHS epochs on ALL data
#   (C chain r1 + d1 + d2 and every data_e*); post_pkg (CPU, background) -> students/S_new/checks.txt + PKG_DONE.
# Same kit, flags, camera, noise and train limits as run_Cd.sh. New folders only (runs/student_Cd_1gpu/<S_new>, students/<S_new>).
# Control (read at the start of every round, no restart needed):
#   $R/STOP_ROUNDS            stop before the next round (the current one finishes)
#   $R/round_<S_new>.env      per-round overrides (EXTRA, PER, EPOCHS, SEED, DATA_REPEAT_NEW=1 lists the newest data twice)
#   no round starts after NOSTART_UTC (default 14:30 UTC 2026-12-05: a round ~1.5 h + desktop scoring before ~10 am PT)
set -uo pipefail
K=/mnt/filesystem-g4/tracks/acp/students/kit_C; R=/mnt/filesystem-g4/tracks/acp/runs/student_Cd_1gpu; RC=/mnt/filesystem-g4/tracks/acp/runs/student_C_1gpu
NOSTART_UTC=${NOSTART_UTC:-2026-12-05T14:30:00Z}
cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status.txt; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
set -a; source $K/flags_C.env; set +a
TEACHER_FILE=$K/teacher_Cd.txt; WANT="pair_M_main_1gpu_036000, iteration 36000"
W_=${W:-13}

collect() {  # out seed env...   (same as run_Cd.sh, with the teacher check)
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already done"; return 0; fi
  export ACP_HANDOVER_DIR=$(cat $TEACHER_FILE)
  st "collect $(basename $out) seed $seed per $PER extra $EXTRA teacher $(basename $ACP_HANDOVER_DIR) (card iteration $(grep -o '"iteration": [0-9]*' $ACP_HANDOVER_DIR/adapter_card.json | head -1)) $*"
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
  st "$(basename $out): $(grep '^DONE' $out.log) ; failed courses $(grep -c ' fail:' $out.log)"
}
train() {  # out init epochs data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student_last.pt ]; then st "$(basename $out) already trained"; return 0; fi
  mkdir -p $out; st "train $(basename $out) from $init, $ep epochs on $*"
  $PYG models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep --lr 3e-4 --init $init --max-gb 80 \
    --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 > $out.train.log 2>&1 || { st "FAILED train $(basename $out)"; exit 1; }
  st "$(basename $out): $(tail -1 $out.train.log | cut -c1-160) | last $(tr -d '\n ' < $out/last.json | cut -c1-160)"
}

# wait for chain C_d
until grep -q " DONE$" $R/status.txt 2>/dev/null; do
  grep -q "FAILED" $R/status.txt 2>/dev/null && { echo "chain C_d FAILED; rounds not started" >> $R/rounds.out; exit 1; }
  sleep 60
done
while pgrep -f "post_pkg.sh $R/C_d " > /dev/null; do sleep 30; done

PREV=C_d; k=2
for NEW in C_e C_f C_g C_h; do
  if [ -f $R/$NEW/student_last.pt ]; then st "rounds: $NEW already trained, skipped"; PREV=$NEW; k=$((k + 1)); continue; fi   # v2: restart-safe
  [ -f $R/STOP_ROUNDS ] && { st "rounds: STOP_ROUNDS found, not starting $NEW"; break; }
  [ "$(date -u +%s)" -ge "$(date -u -d $NOSTART_UTC +%s)" ] && { st "rounds: past $NOSTART_UTC, not starting $NEW"; break; }
  PER=28; EXTRA="single_beams:30,beam_fields:30,log_corridors:20,stairs:20,real_stairs:20"; LV=0-8; EPOCHS=100; SEED=$((43 + k)); DATA_REPEAT_NEW=0
  [ -f $R/round_$NEW.env ] && { . $R/round_$NEW.env; st "rounds: $NEW overrides: $(tr '\n' ' ' < $R/round_$NEW.env)"; }
  st "round $k: $PREV -> $NEW (data_e$k, seed $SEED, $EPOCHS epochs)"
  collect $R/data_e$k $SEED ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$R/$PREV/student_last.pt
  D=($RC/data_r1/data $RC/data_d1/data $RC/data_d2/data); for j in $(seq 1 $k); do D+=($R/data_e$j/data); done
  [ "$DATA_REPEAT_NEW" = 1 ] && D+=($R/data_e$k/data)
  train $R/$NEW $R/$PREV/last_state.pt $EPOCHS "${D[@]}"
  st "$NEW: trained"
  ( nice -n 10 bash $K/post_pkg.sh $R/$NEW $(cat $TEACHER_FILE) /mnt/filesystem-g4/tracks/acp/students/$NEW > /mnt/filesystem-g4/tracks/acp/students/$NEW.pkg.log 2>&1
    st "post_pkg $NEW end: $(ls /mnt/filesystem-g4/tracks/acp/students/$NEW/PKG_DONE 2>/dev/null || echo 'no PKG_DONE')" ) &
  PREV=$NEW; k=$((k + 1))
done
wait
st "rounds DONE"
