#!/bin/bash
# slab19E chain on acp2 (2026-12-07; kit README "slab19E"). Coordinator "launch E" (user "Yes, launch E"; 4x4 fix "Yes, add to E").
#  0. inputs: dev/slab19E/{code, CODE_TREE, START_INFO, flags_slab19E.env, reward_table_{D,E}.py, smoke_check_E.py, launch_slab19E.sh} and
#     the desktop gates HASH_OK / PROBE_E_OK / FLREPLAY_OK (copied from the desktop after they passed); data = dev/slab19D/cfg (GOAL_MD5).
#     Realism-gate caches: the run's cfg / goal file are byte-identical to slab19D's (md5 checked here), so the sha-keyed caches beside them
#     (objaudit_s3_ws768_13ca1254..., seenaudit_rs1_*, .solid_audit.*) are the ones slab19D / slab19Dpl passed with: listed into chain.status.
#  1. acp.slab19_test on the E code (flags off) -> TESTS_OK
#  2. 20-iteration GPU smoke (launch_slab19E.sh ARM=smoke: realism gate in its run.sh) -> smoke_check_E.py -> SMOKE_OK
#  3. the run (ARM=run): runs/slab19E_1gpu to 37,500, pairs every 250 (eval/pair_slab19E_1gpu_<it>), tmux slab19E_train / slab19E_export
# Usage (acp2): tmux new -d -s slab19E_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19E/chain_slab19E.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19E; R=$B/runs; PY=$HOME/acp_env/bin/python; ST=$E/chain.status
CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json; G=$D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
waitrun(){ while [ ! -f $1/DONE ] && [ ! -f $1/FAILED ]; do sleep 20; done; }
say "chain start"
for f in CODE_TREE START_INFO flags_slab19E.env reward_table_D.py reward_table_E.py smoke_check_E.py launch_slab19E.sh HASH_OK PROBE_E_OK FLREPLAY_OK; do
  [ -e $E/$f ] || { say "FAILED: no $E/$f"; exit 7; }; done
[ "$(md5sum $G | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "FAILED: goal md5"; exit 7; }
TH=$(treeh $E/code); [ "$TH" = "$(cat $E/CODE_TREE)" ] || { say "FAILED: code tree $TH"; exit 6; }
say "inputs ok: code $TH, goal $(cat $D/GOAL_MD5 | cut -c1-8), cfg md5 $(md5sum $D/cfg/$CFG | cut -c1-8); realism caches: $(cd $D/cfg && ls -a | grep -E 'audit' | while read f; do echo -n "$f=$(md5sum "$f" | cut -c1-8) "; done)"
{ cat $R/M_main_1gpu/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo
  cat $D/flags_slab19D.env; echo; cat $E/flags_slab19E.env; } > $E/flags_E_all.env
# 1. tests
if [ ! -f $E/TESTS_OK ]; then
  ( cd $E/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.slab19_test $G ) > $E/tests.log 2>&1 && touch $E/TESTS_OK || { say "FAILED: acp.slab19_test (tests.log)"; exit 1; }
  say "tests ok: $(tail -1 $E/tests.log)"
fi
# 2. smoke
if [ ! -f $E/SMOKE_OK ]; then
  busy && { say "FAILED: GPU busy before the smoke"; exit 2; }
  [ -e $R/slab19E_smoke_1gpu ] && mv $R/slab19E_smoke_1gpu $B/_trash/slab19E_smoke_1gpu_$(date -u +%H%M)
  ARM=smoke SMOKE_IT=20 bash $E/launch_slab19E.sh || { say "FAILED smoke launch ($E/launch.log)"; exit 1; }
  say "smoke started"; waitrun $R/slab19E_smoke_1gpu; tmux kill-session -t slab19Esmk_train 2>/dev/null
  [ -f $R/slab19E_smoke_1gpu/DONE ] || { say "FAILED smoke run (runs/slab19E_smoke_1gpu/progress.log, train.out)"; exit 1; }
  grep -qE "Traceback" $R/slab19E_smoke_1gpu/train.out && { say "FAILED smoke: traceback in train.out"; exit 1; }
  CUDA_VISIBLE_DEVICES= SMOKE_ITER_MAX=13 $PY $E/smoke_check_E.py $R/slab19E_smoke_1gpu $E > /dev/null 2>&1
  [ -f $E/SMOKE_OK ] || { say "FAILED smoke check ($E/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E '^E:|iter_s|planner' $E/smoke_summary.txt | cut -c1-400 | tr '\n' ' ')"
fi
n=0; while busy && [ $n -lt 20 ]; do sleep 30; n=$((n + 1)); done
busy && { say "FAILED: GPU busy after the smoke"; exit 2; }
# 3. the run
ARM=run bash $E/launch_slab19E.sh || { say "FAILED run launch ($E/launch.log)"; exit 1; }
say "launched slab19E_1gpu ($R/slab19E_1gpu)"
waitrun $R/slab19E_1gpu
say "run ended: $(ls $R/slab19E_1gpu | grep -E '^(DONE|FAILED)$')"; say "DONE"
