#!/usr/bin/env bash
# Depth-student stairs retrain on the desktop RTX 5090 (user 2026-12-06 "Let's train student on local"; plan
# docs/findings/STUDENT_STAIRS_PLAN_20261206.md; teacher rule: the latest slab19D_8gpu pair in eval/out/slab19D/BEST, never acp2's).
# One GPU job at a time (this chain); every step a capped systemd scope; gate evals take the shared CPU eval lock (gate_S.sh).
#   round k: pick the pair (pick_pair: BEST; the newest scored 8-GPU pair if BEST is stale) + T6 normaliser check ->
#            collect data_s<k>r (teacher records, round 1 only) and data_s<k>d (DAgger with the previous student, D435 noise),
#            course mix of plan section 2 (+ NIST r3 training routes on ours_v4) -> train S<k> from the previous student's
#            last_state.pt (edge-weighted tracker loss etc., plan section 3) -> gate_S.sh (plan section 4) -> PASS: stop; else next round.
# Control: $R/STOP (checked between steps), $R/round_<k>.env (overrides), $R/status.txt (one line per step), $R/DONE / $R/FAILED.
#   systemd-run --user --unit stu-chain --collect -p MemoryMax=2G bash models/acp_depth/kit_S/run_S.sh
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
K=$REPO/models/acp_depth/kit_S; R=$HOME/acp_local/student_S; OLD=$R/old; mkdir -p $R
PY_EVAL=$HOME/Projects/gwbc-x2/.venv/bin/python; PY_GPU=$HOME/miniconda3/envs/g1_train/bin/python
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status.txt; }
fail() { st "FAILED: $*"; echo "$*" > $R/FAILED; exit 1; }
stop_check() { [ -f $R/STOP ] && { st "STOP file found, chain stops"; exit 0; }; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip COURSE_SLOPE_GATE=strict ACP_HOLD_LATCH=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description \
       PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5 ACPD_EXCLUDE=$REPO/models/acp_depth/kit_C/exclude_C.json \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 \
       ACPD_RENDER=gpu MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
TR=$HOME/Projects/terrain-park/terrains/extended_v5_train
# plan section 2 per collect (two collects per round 1: record + DAgger; x 2 seeds): stairs 36 %, slab/blocks 15 %, 4x4s/curbs 15 %,
# wedges/slopes 20 %, homes/street/tight 15 %. garage_stairs left out: the garage stairs route is G3's held-out stair check.
export ACPD_TYPES="stairs,nosed_stairs,real_stairs,home_stairs@$TR,blocks,single_beams,beam_fields,wedges,wedge_field,slopes,homes,street_front,tight_spots"
EXTRA="stairs:18,nosed_stairs:17,real_stairs:18,home_stairs:15,blocks:45,single_beams:17,beam_fields:18,wedges:17,wedge_field:18,slopes:15,homes:15,street_front:15,tight_spots:15"
W_=${W:-9}; LV=0-8; EPOCHS=${EPOCHS:-100}; ROUNDS=${ROUNDS:-2}
OLD_SETS="$OLD/data_r1 $OLD/data_d1 $OLD/data_d2 $OLD/data_e1 $OLD/data_e2 $OLD/data_e3"

pick_pair() {   # -> echoes "<iteration> <dir> <why>"; BEST names the pair; if BEST is older than the newest scored 8-GPU pair's score by > 1 h, that one
  local best bt nd nt
  best=$(sed -n 's/^best pair \([0-9]*\).*/\1/p' $REPO/eval/out/slab19D/BEST | head -1)
  bt=$(stat -c %Y $REPO/eval/out/slab19D/BEST)
  nd=$(ls $REPO/eval/out/slab19D/broad/BROADD_DONE_D* 2>/dev/null | sed 's/.*BROADD_DONE_D//' | sort -n | tail -1)
  nt=$(stat -c %Y $REPO/eval/out/slab19D/broad/BROADD_DONE_D$nd 2>/dev/null || echo 0)
  if [ -n "$nd" ] && [ "$nd" -gt "${best:-0}" ] && [ $((nt - bt)) -gt 3600 ]; then echo "$nd $HOME/acp_robot_candidates/slab19D_$nd stale-BEST(newest-scored)"
  else echo "$best $HOME/acp_robot_candidates/slab19D_$best BEST"; fi
}

collect() {   # out seed nist_list mode(record|dagger) student
  local out=$1 seed=$2 nl=$3 mode=$4 stu=${5:-}
  if grep -q "^DONE" $out.log 2>/dev/null; then st "$(basename $out) already collected"; return 0; fi
  local free; free=$(df --output=avail -B1G / | tail -1 | tr -d ' ')
  [ "$free" -lt 4 ] && fail "disk: ${free} GB free before collect $(basename $out) (need >= 4)"
  st "collect $(basename $out) mode $mode seed $seed pair $(basename $ACP_HANDOVER_DIR) student ${stu:-none} workers $W_"
  systemd-run --user --scope -q -p MemoryMax=${COLLECT_MEM:-36G} -p MemorySwapMax=0 -p CPUQuota=1400% env ACPD_MODE=$mode ${stu:+ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$stu} \
    ACPD_NIST_ROUTES=$nl nice -n 10 $PY_EVAL models/acp_depth/collect.py --out $out --per-type 0 --levels $LV --extra $EXTRA --seed $seed \
    --workers $W_ > $out.log 2>&1 &
  local cp=$! checked=0
  while kill -0 $cp 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ]; then
      mapfile -t S < <(ls $out/ladder/tp/*/summary.json 2>/dev/null | head -3)
      if [ ${#S[@]} -ge 3 ]; then
        # summaries name the local pair copy ("ACP slab19D_<it>, iteration <it>"); its card must point at pair_slab19D_8gpu_<it>
        n=$(grep -l "ACP $(basename $ACP_HANDOVER_DIR), iteration $PAIR_IT" "${S[@]}" | grep -c .); line=$(grep -ho "ACP [A-Za-z0-9_]*, iteration [0-9]*" "${S[0]}" | head -1)
        if [ "$n" = 3 ] && grep -q "pair_slab19D_8gpu_0*$PAIR_IT/" $ACP_HANDOVER_DIR/adapter_card.json; then st "TEACHER CHECK ok ($(basename $out)): 3/3 summaries load '$line'"; checked=1
        else st "TEACHER CHECK FAILED ($(basename $out)): $n/3 name iteration $PAIR_IT; first says '$line'"; pkill -f "collect.py --out $out"; sleep 5; fail "teacher check"; fi
      fi
    fi
  done
  wait $cp
  grep -q "^DONE" $out.log || fail "collect $(basename $out): $(tail -2 $out.log | cut -c1-200)"
  echo "$ACP_HANDOVER_DIR" > $out.teacher
  st "$(basename $out): $(grep '^DONE' $out.log); failed courses $(grep -c ' fail:' $out.log)"
}

train() {     # out init data...
  local out=$1 init=$2; shift 2
  if [ -f $out/student_last.pt ]; then st "$(basename $out) already trained"; return 0; fi
  mkdir -p $out; st "train $(basename $out) from $init, $EPOCHS epochs on $*"
  systemd-run --user --scope -q -p MemoryMax=34G -p MemorySwapMax=0 nice -n 5 $PY_GPU models/acp_depth/train_fine.py --data "$@" --out $out \
    --epochs $EPOCHS --lr 3e-4 --init $init --max-gb 30 --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
    --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample ${TRACK_SAMPLE:-bilinear} --stair-oversample 3 --select edge \
    > $out.train.log 2>&1 || fail "train $(basename $out): $(tail -3 $out.train.log | cut -c1-200)"
  st "$(basename $out): best $(tr -d '\n ' < $out/best.json | cut -c1-260)"
}

if [ "${SMOKE:-0}" = 1 ]; then          # collect smoke: 1 route of 3 types (one from the train folder) + 1 NIST route, DAgger with C_d, 3 workers
  R=$R/smoke; mkdir -p $R; EXTRA="stairs:1,home_stairs:1,homes:1"; export ACPD_TYPES="stairs,home_stairs@$TR,homes"; W_=3
  read PAIR_IT PAIR_DIR WHY < <(pick_pair); export ACP_HANDOVER_DIR=$PAIR_DIR PAIR_IT
  collect $R/data 99 $K/smoke_nist.json dagger $OLD/C_d/student_last.pt; st "SMOKE DONE"; exit 0
fi
[ -f $OLD/C_d/last_state.pt ] || fail "no C_d init state ($OLD/C_d)"
grep -q DONE $OLD/STATUS 2>/dev/null || fail "old data subset not pulled ($OLD/STATUS)"
PREV_STATE=$OLD/C_d/last_state.pt; PREV_STU=$OLD/C_d/student_last.pt; DATA="$OLD_SETS"
st "chain start (rounds $ROUNDS, epochs $EPOCHS, workers $W_)"
for k in $(seq 1 $ROUNDS); do
  stop_check
  [ -f $R/round_$k.env ] && { . $R/round_$k.env; st "round $k overrides: $(tr '\n' ' ' < $R/round_$k.env)"; }
  read PAIR_IT PAIR_DIR WHY < <(pick_pair)
  [ -f $PAIR_DIR/actor.npz ] && [ -f $PAIR_DIR/planner_attn.onnx ] || fail "pair dir $PAIR_DIR incomplete"
  export ACP_HANDOVER_DIR=$PAIR_DIR PAIR_IT
  echo "$PAIR_IT $PAIR_DIR $WHY" > $R/round_$k.pair
  $PY_GPU $K/t6_norm.py $PAIR_DIR $R/round_${k}_t6.json > $R/round_${k}_t6.txt 2>&1 || fail "T6 normaliser check"
  st "round $k: pair slab19D_8gpu $PAIR_IT ($WHY); T6: $(cat $R/round_${k}_t6.txt | cut -c1-220)"
  NL=$R/nist_r$k.json
  if [ $k = 1 ]; then
    python3 -c "import json;L=json.load(open('$K/nist_routes_r1.json'));f=lambda fam,a,b:[x for x in L if x[0]==fam][a:b]
json.dump(f('stairs',0,40)+f('curbs',0,10)+f('wedges',0,10),open('$R/nist_r1a.json','w'));json.dump(f('stairs',40,80)+f('curbs',10,20)+f('wedges',10,20),open('$R/nist_r1b.json','w'))"
    collect $R/data_s1r 61 $R/nist_r1a.json record
    stop_check
    collect $R/data_s1d 62 $R/nist_r1b.json dagger $PREV_STU
    DATA="$DATA $R/data_s1r/data $R/data_s1d/data"
  else
    python3 -c "import json;L=json.load(open('$K/nist_routes_r1.json'));json.dump(L[$((k % 2))::2],open('$NL','w'))"   # half of round 1's routes, new seeds
    collect $R/data_s${k}d $((60 + 2 * k)) $NL dagger $PREV_STU
    DATA="$DATA $R/data_s${k}d/data"
  fi
  stop_check
  train $R/S$k $PREV_STATE $DATA
  echo "$PAIR_IT" > $R/S$k/pair_it.txt
  stop_check
  st "gate S$k (pair $PAIR_IT) start"
  bash $K/gate_S.sh $R/S$k $PAIR_DIR $PAIR_IT > $R/S$k.gate.log 2>&1
  st "gate S$k: $(tail -1 $R/S$k/gate/VERDICT 2>/dev/null || echo 'no verdict')"
  if grep -q "^PASS" $R/S$k/gate/VERDICT 2>/dev/null; then st "S$k passes the gates: chain DONE"; echo "S$k" > $R/DONE; exit 0; fi
  PREV_STATE=$R/S$k/last_state.pt; PREV_STU=$R/S$k/student.pt
done
st "chain DONE (no round passed every gate; see the gate tables)"; echo "none" > $R/DONE
