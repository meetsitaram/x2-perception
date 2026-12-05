#!/usr/bin/env bash
# Chain C_d (2026-12-05 UTC; user 2026-12-04 ~11:45 pm PT: "fine-tune the depth student on the Nebius node"): one DAgger round of the
# robot's student C_c_a against the main run's pair M_main 36,000, then a fine-tune. Same kit, code, camera, noise and flags as the
# 2026-12-03 chain (run_C.sh, flags_C.env); only the teacher, the init and the run folder differ:
#   data_e1: DAgger, student = runs/student_C_1gpu/c_a/student_last.pt (the C_c_a on the robot), D435 noise, seed 44, teacher from
#            $K/teacher_Cd.txt (pair_M_main_1gpu_036000). Teacher check: the first 3 summary.json files must name
#            "pair_M_main_1gpu_036000, iteration 36000", else the collect is stopped (FAILED).
#   C_d:     fine-tune from c_a/last_state.pt, 100 epochs on data_r1 + data_d1 + data_d2 (C chain, teacher 32,500) + data_e1. Labels are
#            the true terrain scans (teacher-independent); the teacher only shapes which states are visited.
# Collect workers run at nice 10 so the node stays responsive. Never writes into student_C_1gpu or students/C_c_a.
set -uo pipefail
K=/mnt/filesystem-g4/tracks/acp/students/kit_C; R=/mnt/filesystem-g4/tracks/acp/runs/student_Cd_1gpu; RC=/mnt/filesystem-g4/tracks/acp/runs/student_C_1gpu
mkdir -p $R; cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status.txt; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
set -a; source $K/flags_C.env; set +a
PER=${PER:-28}; EXTRA=${EXTRA:-"single_beams:30,beam_fields:30,log_corridors:20,stairs:20,real_stairs:20"}; LV=${LV:-0-8}; W=${W:-13}
TEACHER_FILE=$K/teacher_Cd.txt; WANT="pair_M_main_1gpu_036000, iteration 36000"

collect() {  # out seed env...
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already done"; return 0; fi
  export ACP_HANDOVER_DIR=$(cat $TEACHER_FILE)
  st "collect $(basename $out) seed $seed teacher $(basename $ACP_HANDOVER_DIR) (card iteration $(grep -o '"iteration": [0-9]*' $ACP_HANDOVER_DIR/adapter_card.json | head -1)) $*"
  env "$@" nice -n 10 $PYC models/acp_depth/collect.py --out $out --per-type $PER --levels $LV --extra $EXTRA --seed $seed --workers $W > $out.log 2>&1 &
  local cp=$! checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 3 ]; then
        n=$(grep -l "$WANT" "${S[@]}" | wc -l); line=$(grep -ho "pair_[A-Za-z0-9_]*, iteration [0-9]*[^\"]\{0,40\}" "${S[0]}" | head -1)
        if [ $n = 3 ]; then st "TEACHER CHECK ok: 3/3 summaries load '$line'"; checked=1
        else st "TEACHER CHECK FAILED: $n/3 summaries name '$WANT'; first says '$line'; stopping collect"; pkill -P $cp; kill $cp; sleep 5; pkill -f "collect.py --out $out"; exit 1; fi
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

st "chain C_d start (init C_c_a = $RC/c_a; teacher file $(cat $TEACHER_FILE))"
collect $R/data_e1 44 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$RC/c_a/student_last.pt
train $R/C_d $RC/c_a/last_state.pt 100 $RC/data_r1/data $RC/data_d1/data $RC/data_d2/data $R/data_e1/data
st "C_d: trained"
# post-package checks (CPU, nice 10): ONNX parity, tracker export, pair obs check, deploy core parity -> students/C_d/checks.txt + PKG_DONE
st "post_pkg start"; nice -n 10 bash $K/post_pkg.sh $R/C_d $(cat $TEACHER_FILE) /mnt/filesystem-g4/tracks/acp/students/C_d > /mnt/filesystem-g4/tracks/acp/students/C_d.pkg.log 2>&1
st "post_pkg end: $(ls /mnt/filesystem-g4/tracks/acp/students/C_d/PKG_DONE 2>/dev/null || echo 'no PKG_DONE')"
st DONE
