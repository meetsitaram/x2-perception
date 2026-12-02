#!/bin/bash
# fix31 test run (2026-12-02; CPU only, nice 19, never the GPU). Usage: bash run_tests.sh [FLAGS_FILE]  (default flags_fix31_ring.env)
# Writes fix31_build/tests_summary_<flags name>.txt and tlog_<flags name>/*, then DONE_<flags name>; launch.sh gates on them.
# 1 latest.pt = verified copy of the s3_ft1 31,000 backup; 2 unit tests (+ ring_test with ACP_RING_PAD=1); 3 flags-off rollout hash: every
# fix31 / fix31b / fix31r switch unset, rest = flags_fix31.env, fix31 code vs the smpf code (a /tmp copy, deleted) and vs the recorded
# 5111b6847261; all-on hash with FLAGS_FILE; 4 sim smokes: ring flags -> ring_sim_smoke at 31,000 + tread fit of the padded foot;
# other flags -> fix31_sim_smoke at 31,000 / 36,000; 5 pq3 sim smoke with FLAGS_FILE; 6 realism gate with FLAGS_FILE (as run.sh).
B=/mnt/filesystem-g4/tracks/acp; N=$B/runs/fix31_1gpu; FB=$N/fix31_build; PY=$HOME/acp_env/bin/python; C=$N/code
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; FL=${1:-$N/flags_fix31_ring.env}; FL0=$N/flags_fix31.env; CK36=$B/runs/smpf_1gpu/ckpt_036000.pt
TAG=$(basename $FL .env); GT=$B/data/goals/goal_tiles_v5z.json; HASH_REF=5111b6847261
W=$(mktemp -d /tmp/fix31_test.XXXXXX); trap "rm -rf $W" EXIT
cd $FB; TL=tlog_$TAG; mkdir -p $TL; S=$FB/tests_summary_$TAG.txt; : > $S; rm -f $FB/DONE_$TAG
say(){ echo "$*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
say "flags $FL ($(sha256sum $FL | cut -c1-12)); code patches fix31 + fix31b + fix31r + fix31m; $(date -u +%FT%TZ)"
# 1 checkpoint
BK=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; WANT=$(grep ckpt_031000.pt $B/backups/s3_ft1_20261201/ckpt.sha256 | cut -d" " -f1)
[ -f $N/latest.pt ] || cp $BK $N/latest.pt
GOT=$(sha256sum $N/latest.pt | cut -d" " -f1)
say "latest.pt sha256 $GOT want $WANT match=$([ "$GOT" = "$WANT" ] && echo yes || echo NO)"
[ -f $N/approach_state.json ] || cp $B/runs/s3_ft1/approach_state.json $N/ 2>/dev/null
run(){ ( cd $1; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 3600 nice -n 19 $PY -m ${@:2} ); }
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; for v in $UNSET; do unset $v; done
  cd $1; PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 5400 nice -n 19 $PY -m ${@:2} ); }
# 2 unit tests (no flags)
for t in fix31_test stairland_test pq3_test smpf_test pad_routes_test pq3_alt_test; do
  run $C acp.$t > $TL/$t.log 2>&1; say "$t rc=$? $(tail -1 $TL/$t.log | cut -c1-150)"
done
( cd $C; env -u ACP_GOAL_FAM_W PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY acp/ontop_test.py $C > $FB/$TL/ontop_test.log 2>&1 ); say "ontop_test rc=$? $(tail -1 $TL/ontop_test.log)"
( cd $C; ACP_RING_PAD=1 PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.ring_test > $FB/$TL/ring_test.log 2>&1 ); say "ring_test rc=$? $(tail -1 $TL/ring_test.log | cut -c1-150)"
# 3 flags-off hash: every new switch unset, rest = flags_fix31.env; fix31 code vs the smpf code and vs the recorded hash
rsync -a --exclude __pycache__ $B/runs/smpf_1gpu/code/ $W/code_smpf/
NEWF="ACP_PQ3_TOP_OK ACP_FIX_TOP_EDGE_W ACP_FIX_STAIR_MASK ACP_PQ3_STAIR_LAND ACP_PQ3_STAIR_LAND_UP_ONLY ACP_PQ3_STAIR_LAND_W ACP_FT_STD_MULT ACP_PQ3_TOP_W ACP_FIX_STEP_OVER_W ACP_FIX_STEP_OVER_DMIN ACP_AT_D_STANCE ACP_AT_D_PLAN ACP_AT_LIFT_NEAR ACP_AT_GAP_TARGET ACP_FIX_LIFTBIN ACP_RING_PAD ACP_RING_FACE_ALL ACP_FIX_STAIR_LAND_FWD SIM_REALISM_OVERRIDE"
F=$FL0 UNSET="$NEWF" withflags $C acp.pq3_alt_sim_smoke hash $CFG $N/latest.pt 60 > $TL/hash_fix31_off.log 2>&1
F=$FL0 UNSET="$NEWF" withflags $W/code_smpf acp.pq3_alt_sim_smoke hash $CFG $N/latest.pt 60 > $TL/hash_smpf.log 2>&1
h1=$(grep ^HASH $TL/hash_fix31_off.log); h0=$(grep ^HASH $TL/hash_smpf.log)
say "hash(new switches off) fix31=${h1:5:12} smpf=${h0:5:12} identical=$([ -n "$h0" ] && [ "$h1" = "$h0" ] && echo yes || echo NO) recorded=$HASH_REF match=$([ "${h1:5:12}" = "$HASH_REF" ] && echo yes || echo NO)"
F=$FL UNSET="" withflags $C acp.pq3_alt_sim_smoke hash $CFG $N/latest.pt 60 > $TL/hash_on.log 2>&1
h2=$(grep ^HASH $TL/hash_on.log); say "hash(all $TAG on)=${h2:5:12} differs_from_off=$([ -n "$h2" ] && [ "$h2" != "$h1" ] && echo yes || echo NO)"
# 4 sim smokes
if grep -q "^ACP_RING_PAD=1" $FL; then
  F=$FL UNSET="" withflags $C acp.ring_sim_smoke $CFG $N/latest.pt ${SMOKE31:-600} > $TL/ring_smoke_31000.log 2>&1; say "ring_sim_smoke 31000 rc=$? $(tail -1 $TL/ring_smoke_31000.log | cut -c1-200)"
  run $C acp.tread_fit $GT 40 > $TL/tread_fit.log 2>&1; say "tread_fit rc=$? (report only) $(grep -c . $TL/tread_fit.log) lines"
else
  F=$FL UNSET="" withflags $C acp.fix31_sim_smoke $CFG $N/latest.pt ${SMOKE31:-1000} > $TL/smoke_31000.log 2>&1; say "fix31_sim_smoke 31000 rc=$? $(tail -1 $TL/smoke_31000.log | cut -c1-200)"
  F=$FL UNSET="" withflags $C acp.fix31_sim_smoke $CFG $CK36 ${SMOKE36:-1500} > $TL/smoke_36000.log 2>&1; say "fix31_sim_smoke 36000 rc=$? $(tail -1 $TL/smoke_36000.log | cut -c1-200)"
fi
# 5 pq3 sim smoke (s3_rules_test) with every flag of FLAGS_FILE
timeout 5400 bash $C/tests/pq3_sim_smoke.sh $FL $CFG $N/latest.pt > $TL/pq3_sim_smoke.log 2>&1; say "pq3_sim_smoke rc=$? $(tail -1 $TL/pq3_sim_smoke.log | cut -c1-150)"
# 6 realism gate (as run.sh calls it)
( set -a; . <(grep -v "^#" $FL); set +a; cd $C; CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.realism_gate --data $CFG --run $W > $FB/$TL/gate.log 2>&1 ); say "realism_gate rc=$? $(grep '^\[realism\] foot ring' $TL/gate.log | cut -c1-200) | $(tail -1 $TL/gate.log | cut -c1-120)"
say "DONE $(date -u +%FT%TZ)"; touch $FB/DONE_$TAG
