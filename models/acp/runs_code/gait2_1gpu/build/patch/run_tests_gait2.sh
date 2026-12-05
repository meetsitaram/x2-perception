#!/bin/bash
# gait2_1gpu tests (2026-12-03; CPU only, nice 19, never the GPU). Usage: bash run_tests_gait2.sh   -> build/tests_summary_gait2.txt,
# build/tlog/*, build/DONE_tests (written last). Parity code = fix31ol_1gpu/code (= fix31_1gpu/code, tree 5c34232e).
# 1 unit tests (the fix31 / fix31ol set + gait_test + gait2_extra_test); 2 hashes (60 steps, cfg v5z, ckpt 31,000): (a) parity flags on
# gait2 code == parity flags on the parity code (flags-off hash) and == the recorded ring+ol hash; (b) gait2 flags on: differs;
# (c) parity flags with the no-harvest cfg (runs, not compared); 3 sim smokes with gait2 flags + no-harvest cfg from 31,000: gait, overlift,
# ring, pq3; 4 realism gate (no-harvest cfg, gait2 flags).
B=/mnt/filesystem-g4/tracks/acp; G=$B/runs/gait2_1gpu; GB=$G/build; PY=$HOME/acp_env/bin/python; C=$G/code; C0=$B/runs/fix31ol_1gpu/code
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; CFGN=$G/cfg/ft_s3_df_v5z_nh.json; FP=$G/flags_parity.env; FG=$G/flags_gait2.env
CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; W=$(mktemp -d /tmp/gait2_test.XXXXXX); trap "rm -rf $W" EXIT
TL=$GB/tlog; mkdir -p $TL; S=$GB/tests_summary_gait2.txt; : > $S; rm -f $GB/DONE_tests
say(){ echo "$*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
say "gait2 tests $(date -u +%FT%TZ); code $(treeh $C) (parity code $(treeh $C0)); flags_gait2 $(sha256sum $FG | cut -c1-12); cfg_nh $(sha256sum $CFGN | cut -c1-12)"
GOT=$(sha256sum $CK31 | cut -d" " -f1); say "ckpt_031000 sha256 ${GOT:0:12} match=$([ "$GOT" = d43e079a0fcaed571cfa7811f2cfacafcbe2fc437e0b444629afa6347bf2bd30 ] && echo yes || echo NO)"
run(){ ( cd $1; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 3600 nice -n 19 $PY -m ${@:2} ); }
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; cd $1; PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 7200 nice -n 19 $PY -m ${@:2} ); }
for t in fix31_test stairland_test pq3_test smpf_test pad_routes_test pq3_alt_test overlift_test gait_test gait2_extra_test; do
  run $C acp.$t > $TL/$t.log 2>&1; say "$t rc=$? $(tail -1 $TL/$t.log | cut -c1-150)"
done
( cd $C; env -u ACP_GOAL_FAM_W PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY acp/ontop_test.py $C > $TL/ontop_test.log 2>&1 ); say "ontop_test rc=$? $(tail -1 $TL/ontop_test.log)"
( cd $C; ACP_RING_PAD=1 PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.ring_test > $TL/ring_test.log 2>&1 ); say "ring_test rc=$? $(tail -1 $TL/ring_test.log | cut -c1-150)"
# 2 hashes (parallel pairs, as the fix31ol tests)
F=$FP withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_parity_gait2code.log 2>&1 &
F=$FP withflags $C0 acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_parity_paritycode.log 2>&1 &
wait
a=$(grep ^HASH $TL/hash_parity_gait2code.log); b=$(grep ^HASH $TL/hash_parity_paritycode.log)
say "flags-off hash (parity flags, cfg v5z, 60 steps): gait2 code=${a:5:12} parity code=${b:5:12} identical=$([ -n "$a" ] && [ "$a" = "$b" ] && echo yes || echo NO) recorded ring/ol=0f9d91db4362 match=$([ "${a:5:12}" = 0f9d91db4362 ] && echo yes || echo NO)"
F=$FG withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_gait2_on.log 2>&1 &
F=$FP withflags $C acp.pq3_alt_sim_smoke hash $CFGN $CK31 60 > $TL/hash_parity_nh.log 2>&1 &
wait
h2=$(grep ^HASH $TL/hash_gait2_on.log); h3=$(grep ^HASH $TL/hash_parity_nh.log)
say "hash(gait2 flags on, cfg v5z)=${h2:5:12} differs_from_parity=$([ -n "$h2" ] && [ "$h2" != "$a" ] && echo yes || echo NO); hash(parity flags, cfg nh)=${h3:5:12} runs=$([ -n "$h3" ] && echo yes || echo NO)"
# 3 sim smokes, gait2 flags + no-harvest cfg, from 31,000
F=$FG withflags $C acp.gait_sim_smoke $CFGN $CK31 ${SMOKEG:-600} 64 > $TL/gait_smoke_31000.log 2>&1; say "gait_sim_smoke 31000 rc=$? $(grep '^SUMMARY' $TL/gait_smoke_31000.log | cut -c1-400) $(tail -1 $TL/gait_smoke_31000.log | cut -c1-80)"
F=$FG withflags $C acp.overlift_sim_smoke $CFGN $CK31 ${SMOKEOL:-1000} 64 > $TL/ol_smoke_31000.log 2>&1; say "overlift_sim_smoke 31000 rc=$? $(tail -1 $TL/ol_smoke_31000.log | cut -c1-200)"
F=$FG withflags $C acp.ring_sim_smoke $CFGN $CK31 ${SMOKE31:-600} > $TL/ring_smoke_31000.log 2>&1; say "ring_sim_smoke 31000 rc=$? $(tail -1 $TL/ring_smoke_31000.log | cut -c1-200)"
timeout 5400 bash $C/tests/pq3_sim_smoke.sh $FG $CFGN $CK31 > $TL/pq3_sim_smoke.log 2>&1; say "pq3_sim_smoke rc=$? $(tail -1 $TL/pq3_sim_smoke.log | cut -c1-150)"
# 4 realism gate
( set -a; . <(grep -v "^#" $FG); set +a; cd $C; CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.realism_gate --data $CFGN --run $W > $TL/gate.log 2>&1 ); say "realism_gate rc=$? $(tail -1 $TL/gate.log | cut -c1-200)"
say "DONE $(date -u +%FT%TZ)"; touch $GB/DONE_tests
