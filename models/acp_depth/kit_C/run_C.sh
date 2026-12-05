#!/usr/bin/env bash
# Waist depth student DAgger against run C (gaitall_1gpu) on node acp2, one GPU job (2026-12-03, user: "maybe start student dagger
# against the best c run"). Copy of kit_ft1/run_ft1.sh (the 2026-12-01 node pipeline), changed only in:
#   - teacher: read from $K/teacher.txt at every collect step (teacher swap = edit that file; the next collect uses it);
#     start pair_gaitall_1gpu_032000 (283/300 combined routes, best strict-clean count 16/156; overlift 36 %).
#   - held-out tiles: every tile of routes_plan_20261128 + routes_plan_20261201 (C's 161 + 144 eval routes) -> $K/exclude_C.json.
#   - python: acp_env + PYTHONPATH overlays with the DESKTOP numpy 1.26.4 / scipy 1.15.3 / onnxruntime 1.23.2 (the venv's numpy 2.5 /
#     ort 1.31 made seed 2000 of C 33,000 stall on ours_v2 where the desktop succeeds; with the overlay bit-identical). CPU torch 2.11 for
#     the collect workers (cu128 torch + the 8 GB worker cap deadlocks MuJoCo compile, MEMCAP note 2026-11-30).
#   - workers W=13 (acp2 CPU shared with the apparatus scoring of C, evalkit_C/score_C.sh).
# Camera (coordinator 2026-12-03, user rule 2026-11-30 "lets focus on waist cam only"): WAIST mount, pitch -2.0, roll 0.0, spread 2,1,
# hidden mount error 1,1.5,1, delay 60-120 ms = the robot deploy / run_ft1.sh. Flags in $K/flags_C.env.
#   round 1: data_r1 (teacher, perfect maps) + data_d1 (DAgger fine_y3_last + D435 noise) -> c_a (from fine_y3_last, 150 epochs)
#   round 2: data_d2 (DAgger c_a) -> c_b (from c_a, all three sets, 100 epochs)
# Kit (code, init, flags, teacher.txt): $K. Run folder (data, students, status.txt): $R. DONE / FAILED in status.txt.
set -uo pipefail
K=/mnt/filesystem-g4/tracks/acp/students/kit_C; R=/mnt/filesystem-g4/tracks/acp/runs/student_C_1gpu; mkdir -p $R
cd $K/repo
PY=/var/tmp/acp2home/acp_env/bin/python
PYC="env PYTHONPATH=/var/tmp/acp2home/cpupkgs $PY"; PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs $PY"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status.txt; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH
set -a; source $K/flags_C.env; set +a
PER=${PER:-28}; EXTRA=${EXTRA:-"single_beams:30,beam_fields:30,log_corridors:20,stairs:20,real_stairs:20"}; LV=${LV:-0-8}; W=${W:-13}

collect() {  # out seed env...
  local out=$1 seed=$2; shift 2
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already done"; return 0; fi
  export ACP_HANDOVER_DIR=$(cat $K/teacher.txt)
  st "collect $(basename $out) seed $seed teacher $(basename $ACP_HANDOVER_DIR) $*"
  env "$@" $PYC models/acp_depth/collect.py --out $out --per-type $PER --levels $LV --extra $EXTRA --seed $seed --workers $W > $out.log 2>&1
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

if [ "${SMOKE:-0}" = 1 ]; then   # smoke: 1 route per type on 3 types, record + dagger, 1 epoch
  R=$K/smoke; mkdir -p $R; PER=1; EXTRA="stairs:0"; W=3; export ACPD_TYPES=single_beams,stairs,beam_pile
  I=$K/init/fine_y3_last
  collect $R/data_r1 41 ACPD_MODE=record
  collect $R/data_d1 42 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$I/student.pt
  train $R/c_a $I/best_state.pt 1 $R/data_r1/data $R/data_d1/data
  st SMOKE_DONE; exit 0
fi

I=$K/init/fine_y3_last
collect $R/data_r1 41 ACPD_MODE=record
collect $R/data_d1 42 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$I/student.pt
train $R/c_a $I/best_state.pt 150 $R/data_r1/data $R/data_d1/data
collect $R/data_d2 43 ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$R/c_a/student_last.pt
train $R/c_b $R/c_a/last_state.pt 100 $R/data_r1/data $R/data_d1/data $R/data_d2/data
st DONE
