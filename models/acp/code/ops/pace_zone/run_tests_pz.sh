#!/bin/bash
# Tests of the pace-zone build (2026-12-04; CPU only, nice 19, cores 0-11: H_lean's tests use 12-23). Tree = dev/pace_zone/code (= dev/stride_fix/code,
# tree bcea253ca4f0014b, + acp/pace_zone.py, acp/pace_zone_test.py + patch_pace_zone.py). -> tests_pz.txt, tlog/*, TESTS_GREEN (tree hash + flags hash) or TESTS_RED.
for h in /var/tmp/acp2home /var/tmp/acp3home; do [ -x $h/acp_env/bin/python ] && export HOME=$h; done
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/pace_zone; C=$D/code; SF=$B/dev/stride_fix; CC=$SF/code; TA=$B/dev/turn_arm; G=$B/dev/gait_style; R=$B/runs/gaitall_tg_1gpu; PY=$HOME/acp_env/bin/python
CFGC=$R/cfg/ft_s3_df_v5zb_nh_ns.json; CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; CKS=$R/ckpt_035250.pt; TC=$B/runs/T_ctrl_1gpu
TL=$D/tlog; mkdir -p $TL $D/tmp_pool/probe; S=$D/tests_pz.txt; : > $S; rm -f $D/TESTS_GREEN $D/TESTS_RED
# FM = the failing recipe's flags (T_ctrl = M_gait2's, no anchor) with the walk log / probe into our tmp; FN = FM + the two new flags
FM=$D/flags_M_test.env; { sed -e "s#$TC#$D/tmp_pool#g" $TC/flags_T_ctrl.env; echo; } > $FM
grep -v "^#" $FM | grep -q "T_ctrl_1gpu" && { echo "flags not retargeted" >> $S; touch $D/TESTS_RED; exit 1; }
FN=$D/flags_N_test.env; { cat $FM; echo; cat $D/flags_pace_zone.env; } > $FN
say(){ echo "$*" >> $S; }
export PYTHONDONTWRITEBYTECODE=1
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
TH0=$(treeh $C); FH0=$(sha256sum $D/flags_pace_zone.env | cut -c1-16)
say "pace zone tests $(date -u +%FT%TZ); code $TH0 (stride_fix code $(treeh $CC)); flags block $FH0"
run(){ ( cd $1; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 timeout 3600 nice -n 19 taskset -c 0-11 $PY -m ${@:2} ); }
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; [ -n "${FAMW:-}" ] && export ACP_GOAL_FAM_W=$FAMW
  cd $1; PYTHONPATH=/mnt/filesystem-g4/tools:$1:$D:$SF:$TA:$G CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${TH:-2} timeout 10800 nice -n 19 taskset -c 0-11 $PY -m ${@:2} ); }
run $C acp.pace_zone_test > $TL/pace_zone_test.log 2>&1; say "pace_zone_test rc=$? $(tail -1 $TL/pace_zone_test.log)"
F=$FN withflags $C acp.pace_zone_test > $TL/pace_zone_test_on.log 2>&1; say "pace_zone_test (flags on) rc=$? $(tail -1 $TL/pace_zone_test_on.log)"
run $C acp.approach_terms_test > $TL/approach_terms_test.log 2>&1; say "approach_terms_test rc=$? $(tail -1 $TL/approach_terms_test.log | cut -c1-120)"
run $C acp.gait_style_vref_test > $TL/gait_style_vref_test.log 2>&1; say "gait_style_vref_test rc=$? $(tail -1 $TL/gait_style_vref_test.log)"
run $C acp.turn_arm_test $TA/turn_arm_cases.npz > $TL/turn_arm_test.log 2>&1; say "turn_arm_test rc=$? $(tail -1 $TL/turn_arm_test.log)"
run $C acp.gait_style_test $G/A > $TL/gait_style_test.log 2>&1; say "gait_style_test (flags off) rc=$? $(tail -1 $TL/gait_style_test.log)"
F=$FN withflags $C acp.pq_gstyle_rank_test $G/A $B/dev/amp_gait/sc/tlog > $TL/pq_rank_N.log 2>&1; say "pq_gstyle_rank_test (new flags on) rc=$? $(tail -1 $TL/pq_rank_N.log)"
L="gait_test gait2_extra_test gait2_slope_test stride_smax_test pq3_test pq3_alt_test smpf_test pool_feedback_test metrics_v2_test realism_gate_test"
i=0; for t in $L; do { run $C acp.$t > $TL/$t.log 2>&1; echo "rc=$?" > $TL/$t.rc; } & i=$((i + 1)); [ $((i % 3)) = 0 ] && wait; done; wait
for t in $L; do say "$t $(cat $TL/$t.rc 2>/dev/null || echo rc=9) $(tail -1 $TL/$t.log | cut -c1-150)"; done
# arm_terms_test is not in the established suite: its env check fails the same way in the main run's tree (stale stub); reported, not gated
an=$(run $C acp.arm_terms_test 2>&1 | tail -1); ab=$(run $CC acp.arm_terms_test 2>&1 | tail -1); say "arm_terms_test new tree [$an] main run's tree [$ab] same=$([ "$an" = "$ab" ] && echo yes || echo NO)"
F=$FM withflags $C acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_M_new.log 2>&1 &
F=$FM withflags $CC acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_M_cur.log 2>&1 &
F=$FN withflags $C acp.pq3_alt_sim_smoke hash $CFGC $CK31 60 > $TL/hash_N_new.log 2>&1 &
wait
ALL=$(grep -o "^ALL=\"[^\"]*\"" $B/dev/amp_gait/run_tests_amp.sh | head -1 | cut -d\" -f2)
fw(){ s=""; for f in $ALL; do w=0; for kv in $@; do [ "${kv%:*}" = "$f" ] && w=${kv#*:}; done; s="$s$f:$w,"; done; echo ${s%,}; }
MIX=$(fw flat_turns:2 stairs_up:1 corridor:1 ext_single_beams:1 ext_stairs:1)
FULL=$(grep "^ACP_GOAL_FAM_W=" $B/runs/M_gait2_1gpu/flags_used.txt | cut -d= -f2)
F=$FN FAMW=$MIX TH=2 withflags $C acp.gaitall_family_smoke $CFGC $CKS 400 64 > $TL/family_smoke_on.log 2>&1 &
F=$FN FAMW=$FULL TH=3 withflags $C pz_smoke $CFGC $CK31 400 192 > $TL/pz_smoke_full_31000.log 2>&1 &
F=$FN FAMW=$MIX TH=2 withflags $C pz_smoke $CFGC $CK31 400 64 > $TL/pz_smoke_mix_31000.log 2>&1 &
FO=$D/flags_O_test.env; { cat $FM; echo; echo "ACP_PACE_OPEN=1"; } > $FO     # zone off: the same rollout scored with the OLD 1 m rule (info)
F=$FO FAMW=$FULL TH=3 withflags $C pz_smoke $CFGC $CK31 400 192 > $TL/pz_smoke_full_oldrule.log 2>&1 &
F=$FN FAMW=$MIX TH=2 withflags $C ta_smoke $CFGC $CK31 400 64 > $TL/ta_smoke_31000.log 2>&1 &
F=$FN FAMW=$MIX TH=2 withflags $C gs_smoke $CFGC $CK31 400 64 > $TL/gs_smoke_31000.log 2>&1 &
wait
h(){ grep ^HASH $1 | cut -c6-17; }
same(){ [ -n "$1" ] && [ "$1" = "$2" ] && echo yes || echo NO; }
c=$(h $TL/hash_M_new.log); d=$(h $TL/hash_M_cur.log); n=$(h $TL/hash_N_new.log)
say "new flags off hash (T_ctrl flags, 60 steps from 31,000): new=$c bcea253ca4f0014b-tree=$d identical=$(same $c $d)"
say "new flags on: hash=$n runs=$([ -n "$n" ] && echo yes || echo NO) differs_from_off=$([ "$n" != "$c" ] && echo yes || echo no)"
FL=$(grep -h "^FAIL" $TL/family_smoke_on.log | grep -v "every data family has goal envs\|goal episodes restarted on every family" | tr '\n' ';' | cut -c1-300)
say "family_smoke new flags on (flat_turns 2, stairs_up, corridor, single beams, ext_stairs; 400 steps, ckpt_035250) rc=$([ -z "$FL" ] && grep -q '^SUMMARY' $TL/family_smoke_on.log && echo 0 || echo 1) other FAILs [$FL]"
say "pz_smoke full mix 31000 (192 envs x 400) rc=$(grep -q '^ALL PASS' $TL/pz_smoke_full_31000.log && echo 0 || echo 1) $(grep -h '^SUMMARY' $TL/pz_smoke_full_31000.log | cut -c1-2000)"
say "pz_smoke 5-family mix 31000 (64 envs x 400) rc=$(grep -q '^ALL PASS' $TL/pz_smoke_mix_31000.log && echo 0 || echo 1) $(grep -h '^SUMMARY' $TL/pz_smoke_mix_31000.log | cut -c1-2000)"
say "pz_smoke full mix, OLD rule on the same rollout (info, no verdict): $(grep -h '^SUMMARY' $TL/pz_smoke_full_oldrule.log | grep -o '"pace_per_s[^}]*' | cut -c1-600)"
say "ta_smoke 31000 rc=$(grep -q '^ALL PASS' $TL/ta_smoke_31000.log && echo 0 || echo 1) $(grep -h '^SUMMARY' $TL/ta_smoke_31000.log | cut -c1-300)"
say "gs_smoke 31000 rc=$(grep -q '^ALL PASS' $TL/gs_smoke_31000.log && echo 0 || echo 1) $(grep -h '^SUMMARY' $TL/gs_smoke_31000.log | cut -c1-300)"
W=$(mktemp -d /tmp/pz_gate.XXXXXX)
( set -a; . <(grep -v "^#" $FN); set +a; cd $C; SIM_REALISM_OVERRIDE=v_max_cap_mps=0 CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 0-11 $PY -m acp.realism_gate --data $CFGC --run $W > $TL/gate_tests.log 2>&1 ); say "realism_gate (dry run, new flags on, the failing recipe's override v_max_cap_mps=0) rc=$? $(tail -1 $TL/gate_tests.log | cut -c1-200)"
rm -rf $W
TH1=$(treeh $C); say "tree unchanged during the tests: $([ "$TH0" = "$TH1" ] && echo yes || echo NO)"
say "DONE $(date -u +%FT%TZ)"
if grep -q "rc=[1-9]\|identical=NO\|runs=NO\|same=NO\|unchanged during the tests: NO" $S; then touch $D/TESTS_RED; else echo "$TH0 $FH0 $(date -u +%FT%TZ)" > $D/TESTS_GREEN; fi
