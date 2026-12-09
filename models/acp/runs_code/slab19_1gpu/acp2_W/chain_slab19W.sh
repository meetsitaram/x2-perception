#!/bin/bash
# slab19W chain on acp2 (2026-12-07; kit README "slab19W"; coordinator brief: 1 GPU, 12,000 envs, the acp2 recipe, start slab19D_8gpu BEST
# pair 36,000, planner frozen, E's stairs flags with phase 2's heel-over-nose values, 4x4 face-line off, + the wedge rules the data needs).
#  0. inputs: dev/slab19W/{code, CODE_TREE, START_INFO, flags_slab19W.env, reward_table_{D,E,W}.py, smoke_check_W.py, launch_slab19W.sh,
#     derive_objaudit_D.py, GOAL_MD5_W}; before step 3 it waits for the desktop gates HASH_OK (flags-off rollout hash = D's 963e3fbb), PROBE_W_OK (the rule on
#     D 36,000's eval trajectories), W_SIMSMOKE_OK (CPU env with the W flags), copied after they passed.
#  1. data: tools/build_wedge_turn.py on dev/slab19D/cfg (NIST r3 goal file, GOAL_MD5 checked) -> dev/slab19W/cfg; md5 = GOAL_MD5_W;
#     NIST route check (dev/slab19D/nist_r3/route_check_r3.py) -> ROUTES_OK; object audit derived (derive_objaudit_D.py D -> W).
#     The seen / solid audits of the NEW goal file are computed by the realism gate in run.sh (no cache reused).
#  2. acp.slab19_test (flags off) + acp.wedge19_test -> TESTS_OK
#  3. acp2 hand-over (coordinator 2026-12-07): write students/student_S/YIELD_ACP2, wait until no student process (pgrep -f
#     "collect|train_fine") and the GPU is free; never both at once.
#  4. 20-iteration GPU smoke (launch_slab19W.sh ARM=smoke: realism gate in its run.sh) -> smoke_check_W.py -> SMOKE_OK
#  5. the run (ARM=run): runs/slab19W_1gpu to START + 2,000, pairs every 250 (eval/pair_slab19W_1gpu_<it>), tmux slab19W_train / slab19W_export
# Usage (acp2): tmux new -d -s slab19W_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19W/chain_slab19W.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19W; ES=$B/dev/slab19E; R=$B/runs; PY=$HOME/acp_env/bin/python; ST=$E/chain.status
CFGD=ft_s3_df_v5zb_app_rs_v3c_slab19D.json; GD=$D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json
CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D_W.json; G=$E/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D_W.json
YIELD=$B/students/student_S/YIELD_ACP2
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
student(){ pgrep -f "collect|train_fine" > /dev/null; }
waitrun(){ while [ ! -f $1/DONE ] && [ ! -f $1/FAILED ]; do sleep 20; done; }
say "chain start"
for f in CODE_TREE START_INFO flags_slab19W.env reward_table_D.py reward_table_E.py reward_table_W.py smoke_check_W.py launch_slab19W.sh derive_objaudit_D.py GOAL_MD5_W; do
  [ -e $E/$f ] || { say "FAILED: no $E/$f"; exit 7; }; done
[ "$(md5sum $GD | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "FAILED: D goal md5"; exit 7; }
TH=$(treeh $E/code); [ "$TH" = "$(cat $E/CODE_TREE)" ] || { say "FAILED: code tree $TH"; exit 6; }
. $E/START_INFO
[ "$(sha256sum $START_CKPT | cut -c1-16)" = "${START_SHA16:-x}" ] || { say "FAILED: start checkpoint sha"; exit 6; }
say "inputs ok: code $TH, D goal $(cut -c1-8 $D/GOAL_MD5), start $START_CKPT"
{ cat $R/M_main_1gpu/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo
  cat $D/flags_slab19D.env; echo; cat $ES/flags_slab19E.env; echo; cat $E/flags_slab19W.env; } > $E/flags_W_all.env
# 1. data
if [ ! -f $E/ROUTES_OK ]; then
  mkdir -p $E/cfg
  ( cd $E/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY tools/build_wedge_turn.py $GD $D/cfg/$CFGD $E/cfg ) > $E/build.log 2>&1 || { say "FAILED: build_wedge_turn (build.log)"; exit 1; }
  [ "$(md5sum $G | cut -c1-32)" = "$(cat $E/GOAL_MD5_W)" ] || { say "FAILED: W goal md5 $(md5sum $G | cut -c1-8) != desktop $(cut -c1-8 $E/GOAL_MD5_W)"; exit 1; }
  ( cd $E/code && CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY $D/nist_r3/route_check_r3.py $G $D/nist_r3/r3/hmap_ext_v5zb_app_v3_phys_nistfix_r3_40mm.npz $E/route_check_r3.json ) > $E/route_check.log 2>&1
  grep -q "^ROUTES_OK" $E/route_check.log || { say "FAILED: NIST route check (route_check.log)"; exit 1; }
  ( cd $E/code && CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY $E/derive_objaudit_D.py $GD $G ) >> $E/build.log 2>&1 || { say "FAILED: derive objaudit (build.log)"; exit 1; }
  touch $E/ROUTES_OK; say "data ok: $(grep -E '^wedge_turn' $E/build.log | cut -c1-200); goal $(md5sum $G | cut -c1-8); routes ok; objaudit derived"
fi
# 2. tests
if [ ! -f $E/TESTS_OK ]; then
  ( cd $E/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.slab19_test $G && CUDA_VISIBLE_DEVICES= ACP_WEDGE=1 nice -n 10 $PY -m acp.wedge19_test ) > $E/tests.log 2>&1 \
    && grep -q WEDGE19_OK $E/tests.log && touch $E/TESTS_OK || { say "FAILED: tests (tests.log)"; exit 1; }
  say "tests ok"
fi
# desktop gates (copied in when they pass; a *_FAIL file stops the chain)
n=0; while [ ! -f $E/HASH_OK ] || [ ! -f $E/PROBE_W_OK ] || [ ! -f $E/W_SIMSMOKE_OK ]; do
  ls $E/*_FAIL 2>/dev/null | grep -q . && { say "FAILED: desktop gate $(ls $E/*_FAIL)"; exit 7; }
  sleep 60; n=$((n + 1)); [ $((n % 30)) = 0 ] && say "waiting for desktop gates ($n min): $(cd $E && ls HASH_OK PROBE_W_OK W_SIMSMOKE_OK 2>/dev/null | tr '\n' ' ')"; done
say "desktop gates present: HASH_OK PROBE_W_OK W_SIMSMOKE_OK"
# 3. acp2 hand-over from the student
if [ ! -f $E/SMOKE_OK ] || [ ! -e $R/slab19W_1gpu ]; then
  touch $YIELD; say "YIELD_ACP2 written; waiting for the student to leave acp2"
  n=0; while student || busy; do sleep 60; n=$((n + 1)); [ $((n % 30)) = 0 ] && say "still waiting ($n min): student $(student && echo yes || echo no), GPU busy $(busy && echo yes || echo no)"; done
  say "acp2 free (no student process, GPU idle)"
fi
# 4. smoke
if [ ! -f $E/SMOKE_OK ]; then
  [ -e $R/slab19W_smoke_1gpu ] && mv $R/slab19W_smoke_1gpu $B/_trash/slab19W_smoke_1gpu_$(date -u +%H%M)
  ARM=smoke SMOKE_IT=20 bash $E/launch_slab19W.sh || { say "FAILED smoke launch ($E/launch.log)"; exit 1; }
  say "smoke started"; waitrun $R/slab19W_smoke_1gpu; tmux kill-session -t slab19Wsmk_train 2>/dev/null
  [ -f $R/slab19W_smoke_1gpu/DONE ] || { say "FAILED smoke run (runs/slab19W_smoke_1gpu/progress.log, train.out)"; exit 1; }
  grep -qE "Traceback" $R/slab19W_smoke_1gpu/train.out && { say "FAILED smoke: traceback in train.out"; exit 1; }
  CUDA_VISIBLE_DEVICES= $PY $E/smoke_check_W.py $R/slab19W_smoke_1gpu $E > /dev/null 2>&1
  [ -f $E/SMOKE_OK ] || { say "FAILED smoke check ($E/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E '^W:|iter_s|planner' $E/smoke_summary.txt | cut -c1-500 | tr '\n' ' ')"
fi
n=0; while busy && [ $n -lt 20 ]; do sleep 30; n=$((n + 1)); done
busy && { say "FAILED: GPU busy after the smoke"; exit 2; }
student && { say "FAILED: a student process started on acp2 after the smoke"; exit 2; }
# 5. the run
ARM=run bash $E/launch_slab19W.sh || { say "FAILED run launch ($E/launch.log)"; exit 1; }
say "launched slab19W_1gpu ($R/slab19W_1gpu)"
waitrun $R/slab19W_1gpu
say "run ended: $(ls $R/slab19W_1gpu | grep -E '^(DONE|FAILED)$')"; say "DONE"
