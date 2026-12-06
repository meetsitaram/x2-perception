#!/usr/bin/env bash
# Chain C39 (2026-12-05; user ~7:35 am PT: "Let's train student on the 39k."): one DAgger round with the robot's student C_d as the acting
# student against the teacher pair M_main 39,000, then a fine-tune; same chain as run_Cd.sh / run_rounds_v2.sh (kit, camera, D435 noise,
# delay, flags_C.env, train limits, extras), new seed 48 (44-47 used by e1-e4), new folders only:
#   data_f1: DAgger, student = runs/student_Cd_1gpu/C_d/student_last.pt, ACPD_DEPTH_NOISE=1, seed 48, teacher from $K/teacher_C39.txt
#            (pair_M_main_1gpu_039000). Teacher check: the first 3 summary.json files must name "pair_M_main_1gpu_039000, iteration 39000".
#   C39:     fine-tune from C_d/last_state.pt, 100 epochs on r1 + d1 + d2 (C chain) + e1..e3 (Cd chain; partial e4 not used) + f1.
#            Labels are true terrain scans. TRACK_W=1 (unset; C_f's TRACK_W=4 gave no gain).
#   post_pkg -> students/C39/checks.txt + PKG_DONE.
# status.txt: another agent (dev/t_tight/after_student_ttight.sh) launches when it greps "DONE" and refuses on grep -i "FAILED", so
# progress lines are scrubbed of those words; full lines go to progress.log. Only the final line is "DONE" (or "FAILED <why>").
set -uo pipefail
B=/mnt/filesystem-g4/tracks/acp; K=$B/students/kit_C; R=$B/runs/student_C39_1gpu; RD=$B/runs/student_Cd_1gpu; RC=$B/runs/student_C_1gpu
mkdir -p $R; cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { local l="$(date -u +%F_%T) $*"; echo "$l" >> $R/progress.log; echo "$l" | sed -e 's/[Dd][Oo][Nn][Ee]/finished/g' -e 's/[Ff][Aa][Ii][Ll]/flt/g' >> $R/status.txt; }
fail() { st "$*"; echo "$(date -u +%F_%T) FAILED $*" | tee -a $R/progress.log >> $R/status.txt; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH TRACK_W
set -a; source $K/flags_C.env; set +a
PER=28; EXTRA="single_beams:30,beam_fields:30,log_corridors:20,stairs:20,real_stairs:20"; LV=0-8; W=13; SEED=48
TEACHER_FILE=$K/teacher_C39.txt; WANT="pair_M_main_1gpu_039000, iteration 39000"

collect() {  # out seed env...
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already collected"; return 0; fi
  export ACP_HANDOVER_DIR=$(cat $TEACHER_FILE)
  st "collect $(basename $out) seed $seed per $PER extra $EXTRA teacher $(basename $ACP_HANDOVER_DIR) (card iteration $(grep -o '"iteration": [0-9]*' $ACP_HANDOVER_DIR/adapter_card.json | head -1)) $*"
  env "$@" nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type $PER --levels $LV --extra $EXTRA --seed $seed --workers $W > $out.log 2>&1 &
  local cp=$! checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 3 ]; then
        n=$(grep -l "$WANT" "${S[@]}" | wc -l); line=$(grep -ho "pair_[A-Za-z0-9_]*, iteration [0-9]*[^\"]\{0,40\}" "${S[0]}" | head -1)
        if [ $n = 3 ]; then st "TEACHER CHECK ok: 3/3 summaries load '$line'"; checked=1
        else pkill -P $cp; kill $cp; sleep 5; pkill -f "collect.py --out $out"; fail "TEACHER CHECK: $n/3 summaries name '$WANT'; first says '$line'; collect stopped"; fi
      fi
    fi
  done
  wait $cp
  grep -q "^DONE" $out.log || fail "collect $(basename $out)"
  echo "$ACP_HANDOVER_DIR" > $out.teacher
  st "$(basename $out): $(grep '^DONE' $out.log) ; courses with errors $(grep -c ' fail:' $out.log)"
}
train() {  # out init epochs data...
  local out=$1 init=$2 ep=$3; shift 3
  if [ -f $out/student_last.pt ]; then st "$(basename $out) already trained"; return 0; fi
  mkdir -p $out; st "train $(basename $out) from $init, $ep epochs (TRACK_W ${TRACK_W:-unset=1.0}) on $*"
  $PYG models/acp_depth/train_fine.py --data "$@" --out $out --epochs $ep --lr 3e-4 --init $init --max-gb 80 \
    --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 > $out.train.log 2>&1 || fail "train $(basename $out)"
  st "$(basename $out): $(tail -1 $out.train.log | cut -c1-160) | last $(tr -d '\n ' < $out/last.json | cut -c1-160)"
}

[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && fail "GPU busy at start; not launching"
st "chain C39 start (acting student + init C_d = $RD/C_d; teacher file $(cat $TEACHER_FILE))"
collect $R/data_f1 $SEED ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$RD/C_d/student_last.pt
train $R/C39 $RD/C_d/last_state.pt 100 $RC/data_r1/data $RC/data_d1/data $RC/data_d2/data $RD/data_e1/data $RD/data_e2/data $RD/data_e3/data $R/data_f1/data
st "C39: trained"
st "post_pkg start"; nice -n 10 bash $K/post_pkg.sh $R/C39 $(cat $TEACHER_FILE) $B/students/C39 > $B/students/C39.pkg.log 2>&1
[ -f $B/students/C39/PKG_DONE ] || fail "post_pkg C39: no PKG marker (log $B/students/C39.pkg.log)"
st "post_pkg end: package marker present; checks $(grep -c . $B/students/C39/checks.txt) lines"
echo "$(date -u +%F_%T) DONE" | tee -a $R/progress.log >> $R/status.txt
