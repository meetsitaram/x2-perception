#!/bin/bash
# fix31ol tests (2026-12-03; CPU only, nice 19, never the GPU). Usage: bash run_tests_ol.sh [FLAGS_FILE] (default flags_fix31_ring_ol.env)
# Writes fix31_build/tests_summary_<flags name>.txt, tlog_<flags name>/*, DONE_<flags name>.
# 1 unit tests (fix31 set + ring_test + overlift_test); 2 hashes: (a) live ring flags on the patched code == on the pre-patch copy
# code_pre_ol == recorded 0f9d91db4362; (b) every new switch unset (fix31 list + ACP_OVERLIFT*) on flags_fix31.env == 5111b6847261;
# (c) FLAGS_FILE on: differs; 3 sim smokes with FLAGS_FILE: ring_sim_smoke at 31,000, overlift_sim_smoke at 31,000 (the restart point)
# and at the newest fix31 checkpoint; 4 pq3 sim smoke; 5 realism gate.
B=/mnt/filesystem-g4/tracks/acp; N=$B/runs/fix31_1gpu; FB=$N/fix31_build; PY=$HOME/acp_env/bin/python; C=$N/code; C0=$FB/code_pre_ol
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; FL=${1:-$N/flags_fix31_ring_ol.env}; FLR=$N/flags_fix31_ring.env; FL0=$N/flags_fix31.env
CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; CKN=${CKN:-$(ls $N/ckpt_*.pt | sort | tail -1)}
TAG=$(basename $FL .env); W=$(mktemp -d /tmp/fix31ol_test.XXXXXX); trap "rm -rf $W" EXIT
cd $FB; TL=tlog_$TAG; mkdir -p $TL; S=$FB/tests_summary_$TAG.txt; : > $S; rm -f $FB/DONE_$TAG
say(){ echo "$*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
say "flags $FL ($(sha256sum $FL | cut -c1-12)); code patches fix31 + fix31b + fix31r + fix31m + fix31ol; $(date -u +%FT%TZ)"
GOT=$(sha256sum $CK31 | cut -d" " -f1); say "ckpt_031000 backup sha256 ${GOT:0:12} match=$([ "$GOT" = d43e079a0fcaed571cfa7811f2cfacafcbe2fc437e0b444629afa6347bf2bd30 ] && echo yes || echo NO)"
run(){ ( cd $1; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 3600 nice -n 19 $PY -m ${@:2} ); }
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; for v in $UNSET; do unset $v; done
  cd $1; PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 5400 nice -n 19 $PY -m ${@:2} ); }
for t in fix31_test stairland_test pq3_test smpf_test pad_routes_test pq3_alt_test overlift_test; do
  run $C acp.$t > $TL/$t.log 2>&1; say "$t rc=$? $(tail -1 $TL/$t.log | cut -c1-150)"
done
( cd $C; env -u ACP_GOAL_FAM_W PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY acp/ontop_test.py $C > $FB/$TL/ontop_test.log 2>&1 ); say "ontop_test rc=$? $(tail -1 $TL/ontop_test.log)"
( cd $C; ACP_RING_PAD=1 PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.ring_test > $FB/$TL/ring_test.log 2>&1 ); say "ring_test rc=$? $(tail -1 $TL/ring_test.log | cut -c1-150)"
# 2 hashes
F=$FLR UNSET="" withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_ring_new.log 2>&1
F=$FLR UNSET="" withflags $C0 acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_ring_pre.log 2>&1
a=$(grep ^HASH $TL/hash_ring_new.log); b=$(grep ^HASH $TL/hash_ring_pre.log)
say "hash(live ring flags) patched=${a:5:12} pre-patch=${b:5:12} identical=$([ -n "$a" ] && [ "$a" = "$b" ] && echo yes || echo NO) recorded=0f9d91db4362 match=$([ "${a:5:12}" = 0f9d91db4362 ] && echo yes || echo NO)"
NEWF="ACP_PQ3_TOP_OK ACP_FIX_TOP_EDGE_W ACP_FIX_STAIR_MASK ACP_PQ3_STAIR_LAND ACP_PQ3_STAIR_LAND_UP_ONLY ACP_PQ3_STAIR_LAND_W ACP_FT_STD_MULT ACP_PQ3_TOP_W ACP_FIX_STEP_OVER_W ACP_FIX_STEP_OVER_DMIN ACP_AT_D_STANCE ACP_AT_D_PLAN ACP_AT_LIFT_NEAR ACP_AT_GAP_TARGET ACP_FIX_LIFTBIN ACP_RING_PAD ACP_RING_FACE_ALL ACP_FIX_STAIR_LAND_FWD SIM_REALISM_OVERRIDE ACP_OVERLIFT ACP_OVERLIFT_W ACP_OVERLIFT_M ACP_OVERLIFT_LOOK"
F=$FL0 UNSET="$NEWF" withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_off.log 2>&1
h1=$(grep ^HASH $TL/hash_off.log); say "hash(all new switches off) =${h1:5:12} recorded=5111b6847261 match=$([ "${h1:5:12}" = 5111b6847261 ] && echo yes || echo NO)"
F=$FL UNSET="" withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_on.log 2>&1
h2=$(grep ^HASH $TL/hash_on.log); say "hash($TAG on)=${h2:5:12} differs_from_ring=$([ -n "$h2" ] && [ "$h2" != "$a" ] && echo yes || echo NO)"
# 3 sim smokes
F=$FL UNSET="" withflags $C acp.ring_sim_smoke $CFG $CK31 ${SMOKE31:-600} > $TL/ring_smoke_31000.log 2>&1; say "ring_sim_smoke 31000 rc=$? $(tail -1 $TL/ring_smoke_31000.log | cut -c1-200)"
F=$FL UNSET="" withflags $C acp.overlift_sim_smoke $CFG $CK31 ${SMOKEOL:-1000} 64 > $TL/ol_smoke_31000.log 2>&1; say "overlift_sim_smoke 31000 rc=$? $(tail -1 $TL/ol_smoke_31000.log | cut -c1-200)"
F=$FL UNSET="" withflags $C acp.overlift_sim_smoke $CFG $CKN ${SMOKEOL:-1000} 64 > $TL/ol_smoke_newest.log 2>&1; say "overlift_sim_smoke $(basename $CKN) rc=$? $(tail -1 $TL/ol_smoke_newest.log | cut -c1-200)"
# 4 pq3 sim smoke, 5 realism gate
timeout 5400 bash $C/tests/pq3_sim_smoke.sh $FL $CFG $CK31 > $TL/pq3_sim_smoke.log 2>&1; say "pq3_sim_smoke rc=$? $(tail -1 $TL/pq3_sim_smoke.log | cut -c1-150)"
( set -a; . <(grep -v "^#" $FL); set +a; cd $C; CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.realism_gate --data $CFG --run $W > $FB/$TL/gate.log 2>&1 ); say "realism_gate rc=$? $(grep '^\[realism\] foot ring' $TL/gate.log | cut -c1-200) | $(tail -1 $TL/gate.log | cut -c1-120)"
say "DONE $(date -u +%FT%TZ)"; touch $FB/DONE_$TAG
