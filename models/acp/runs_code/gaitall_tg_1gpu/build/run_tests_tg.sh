#!/bin/bash
# gaitall_tg_1gpu tests (2026-12-03; CPU only, nice 19, never the GPU), node acp3. -> build/tests_summary_tg.txt, build/tlog/*, build/DONE_tests.
# 1 unit tests: turn_gate_test + C's set; 2 hashes: parity flags, new code == C code == 0f9d91db4362; C's flags (gate off) new code == C code
# on C's cfg; tg flags runs; 3 effective learning settings = stage 3; 4 turn-gate sim smoke from C's newest checkpoint (gate on, and off
# for comparison); family smoke (tg flags, new code) beside C code + C flags; 5 realism gate (tg flags, new code).
export HOME=${HOME_OVERRIDE:-/var/tmp/acp3home}
B=/mnt/filesystem-g4/tracks/acp; N=$B/runs/gaitall_tg_1gpu; NB=$N/build; PY=$HOME/acp_env/bin/python; C=$N/code; CC=$B/runs/gaitall_1gpu/code
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; CFGC=$N/cfg/ft_s3_df_v5zb_nh_ns.json; FP=$B/runs/gait2_1gpu/flags_parity.env
FC=$B/runs/gaitall_1gpu/flags_gaitall.env; FT=$N/flags_gaitall_tg.env
CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; CKN=${CKN:-$NB/test_ckpt.pt}
TL=$NB/tlog; mkdir -p $TL; S=$NB/tests_summary_tg.txt; : > $S; rm -f $NB/DONE_tests
say(){ echo "$*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
say "tg tests $(date -u +%FT%TZ); code $(treeh $C) (C code $(treeh $CC)); flags_tg $(sha256sum $FT | cut -c1-12); smoke ckpt $(sha256sum $CKN | cut -c1-12)"
run(){ ( cd $1; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 3600 nice -n 19 $PY -m ${@:2} ); }
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; [ -n "${FAMW:-}" ] && export ACP_GOAL_FAM_W=$FAMW; [ -n "${GATE:-}" ] && export ACP_TURN_GATE=$GATE
  cd $1; PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= timeout 10800 nice -n 19 $PY -m ${@:2} ); }
# 1 unit tests
L="turn_gate_test fix31_test stairland_test pq3_test smpf_test pad_routes_test pq3_alt_test overlift_test gait_test gait2_extra_test gait2_slope_test stride_smax_test metrics_v2_test realism_gate_test"
i=0; for t in $L; do { run $C acp.$t > $TL/$t.log 2>&1; echo "rc=$?" > $TL/$t.rc; } & i=$((i + 1)); [ $((i % 4)) = 0 ] && wait; done; wait
for t in $L; do say "$t $(cat $TL/$t.rc 2>/dev/null || echo rc=9) $(tail -1 $TL/$t.log | cut -c1-150)"; done
( cd $C; env -u ACP_GOAL_FAM_W PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY acp/ontop_test.py $C > $TL/ontop_test.log 2>&1 ); say "ontop_test rc=$? $(tail -1 $TL/ontop_test.log)"
( cd $C; ACP_RING_PAD=1 PYTHONPATH=$C CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.ring_test > $TL/ring_test.log 2>&1 ); say "ring_test rc=$? $(tail -1 $TL/ring_test.log | cut -c1-150)"
# 2 hashes
F=$FP withflags $C acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_parity_new.log 2>&1 &
F=$FP withflags $CC acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $TL/hash_parity_C.log 2>&1 &
F=$FC withflags $C acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_cflags_new.log 2>&1 &
F=$FC withflags $CC acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_cflags_C.log 2>&1 &
wait
F=$FT withflags $C acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_tgflags_new.log 2>&1
h(){ grep ^HASH $1 | cut -c6-17; }
a=$(h $TL/hash_parity_new.log); b=$(h $TL/hash_parity_C.log); c=$(h $TL/hash_cflags_new.log); d=$(h $TL/hash_cflags_C.log); e=$(h $TL/hash_tgflags_new.log)
say "flags-off hash (parity flags, cfg v5z, 60 steps): new=$a C=$b identical=$([ -n "$a" ] && [ "$a" = "$b" ] && echo yes || echo NO) recorded=0f9d91db4362 match=$([ "$a" = 0f9d91db4362 ] && echo yes || echo NO)"
say "C flags (gate off), C cfg: new=$c C=$d identical=$([ -n "$c" ] && [ "$c" = "$d" ] && echo yes || echo NO)"
say "tg flags + C cfg: hash=$e runs=$([ -n "$e" ] && echo yes || echo NO)"
# 3 effective learning settings
F=$FT withflags $C acp.gaitall_ft_effective --want-stage3 > $TL/ft_effective.log 2>&1; say "ft_effective rc=$? $(grep -h "STAGE3" $TL/ft_effective.log | tr '\n' ' ' | cut -c1-200)"
# 4 smokes from C's newest checkpoint
F=$FT FAMW=flat_turns:10 withflags $C acp.turn_gate_sim_smoke $CFGC $CKN ${SMOKET:-800} 96 > $TL/tg_smoke_on.log 2>&1 &
F=$FT FAMW=flat_turns:10 GATE=0 withflags $C acp.turn_gate_sim_smoke $CFGC $CKN ${SMOKET:-800} 96 > $TL/tg_smoke_off.log 2>&1 &
wait
say "turn_gate_sim_smoke gate on rc=$(grep -q '^ALL PASS' $TL/tg_smoke_on.log && echo 0 || echo 1) $(grep -h '^FAIL\|^SUMMARY' $TL/tg_smoke_on.log | tr '\n' ' ' | cut -c1-500) $(tail -1 $TL/tg_smoke_on.log | cut -c1-100)"
say "turn_gate_sim_smoke gate off (info) $(grep -h '^SUMMARY' $TL/tg_smoke_off.log | cut -c1-400)"
F=$FT withflags $C acp.gaitall_family_smoke $CFGC $CKN ${SMOKEF:-400} ${SMOKEFN:-80} > $TL/family_smoke_new.log 2>&1; r1=$?
F=$FC withflags $CC acp.gaitall_family_smoke $CFGC $CKN ${SMOKEF:-400} ${SMOKEFN:-80} > $TL/family_smoke_C.log 2>&1; r2=$?
say "family_smoke new+tg rc=$r1 [$(grep -h '^FAIL' $TL/family_smoke_new.log | tr '\n' ';' | cut -c1-300)] | C code+C flags rc=$r2 [$(grep -h '^FAIL' $TL/family_smoke_C.log | tr '\n' ';' | cut -c1-300)]"
# 5 realism gate
W=$(mktemp -d /tmp/tg_gate.XXXXXX)
( set -a; . <(grep -v "^#" $FT); set +a; cd $C; CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.realism_gate --data $CFGC --run $W > $TL/gate_tests.log 2>&1 ); say "realism_gate rc=$? $(tail -1 $TL/gate_tests.log | cut -c1-200)"
rm -rf $W
say "DONE $(date -u +%FT%TZ)"; touch $NB/DONE_tests
