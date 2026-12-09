#!/bin/bash
# slab19D chain on acp2 (2026-12-06; kit README "slab19D"). Steps, any failure = FAILED <why> in dev/slab19D/chain.status, no launch:
#  1. data: tools/build_slab19D.py from the v3c source -> dev/slab19D/cfg (goal file md5 must equal the desktop build, GOAL_MD5);
#     derive_objaudit_D.py; acp.slab19_test (flags off) -> TESTS_OK; probe_slab19D.py with the D flags (CPU) -> PROBE_OK.
#     Then wait for the desktop gates PARITY_OK and SMOKE_OK_DESKTOP (copied from the desktop; DESKTOP_FAILED aborts); reward table (launcher).
#  2. stop slab19C after its pair 35,500 is exported (DONE / .fail; at most WAIT_MIN minutes, then stop anyway). Pairs are kept;
#     tmux slab19C_train and slab19C_export are ended.
#  3. 20-iteration GPU smoke (launch_slab19D.sh ARM=smoke) -> smoke_check_D.py (ITER_MAX 13 s at 12,000 envs) -> SMOKE_OK.
#  4. the run (ARM=run, START .. START + 3,000, pairs every 500 in eval/pair_slab19D_1gpu_<it>).
# Usage: tmux new -d -s slab19D_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19D/chain_slab19D.sh"
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; R=$B/runs; ST=$D/chain.status; PY=$HOME/acp_env/bin/python
WAIT_MIN=${WAIT_MIN:-90}
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
waitrun(){ while [ ! -f $1/DONE ] && [ ! -f $1/FAILED ]; do sleep 60; done; }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
say "chain start"
for f in GOAL_MD5 START_INFO CODE_TREE flags_slab19D.env flags_slab19C.env flags_slab19_block.env; do
  [ -f $D/$f ] || { say "FAILED: no $D/$f"; exit 1; }; done
# 1. data, tests, probe
if [ ! -f $D/PROBE_OK ]; then
  mkdir -p $D/cfg
  # NIST round 3 (2026-12-06, coordinator "wedge OK"; files local-only in $D/nist_r3, never in tracked files): the v3c source goal file
  # with the r3 app_nist walls + a source cfg naming the r3 rasters by absolute path ($D/r3src); its object-audit cache from the v3c cache
  # + the r3 apparatus solid-audit stamp ($D/nist_r3/stamp, eval/tools/audit_app_tiles.py on the desktop; re-judged here by the gate rule)
  V3C=$B/data/goals/goal_tiles_v5zb_app_rs_v3c.json; R3S=$D/r3src
  $PY $D/nist_r3/apply_nist_r3.py $D/nist_r3/r3 $V3C $B/data/cfg/ft_s3_df_v5zb_app_rs_v3c.json $R3S > $D/build.log 2>&1 \
    || { say "FAILED: apply_nist_r3 (build.log)"; exit 1; }
  ( cd $D/code && CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY $D/nist_r3/derive_objaudit_r3.py $V3C $R3S/goal_tiles_v5zb_app_rs_v3c.json $D/nist_r3/stamp ) >> $D/build.log 2>&1 \
    || { say "FAILED: derive_objaudit_r3 (build.log)"; exit 1; }
  ( cd $D/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY tools/build_slab19D.py $R3S/goal_tiles_v5zb_app_rs_v3c.json $R3S/ft_s3_df_v5zb_app_rs_v3c.json $D/cfg ) >> $D/build.log 2>&1 \
    || { say "FAILED: build_slab19D (build.log)"; exit 1; }
  G=$D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json
  [ "$(md5sum $G | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "FAILED: goal tiles md5 $(md5sum $G | cut -c1-12) != desktop $(cut -c1-12 $D/GOAL_MD5)"; exit 1; }
  say "cfg loads: $($PY -c "import json,hashlib;c=json.load(open('$D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json'));m=lambda p:hashlib.md5(open(p,'rb').read()).hexdigest()[:8];G=json.load(open(c['goal_tiles']['file']));print('hmap',m(c['hmap']),'hmap_phys',m(c['hmap_phys']),'app_nist walls',len(G['tile_walls']['app_nist']),hashlib.md5(json.dumps(G['tile_walls']['app_nist']).encode()).hexdigest()[:8],'goal',m(c['goal_tiles']['file']))")"
  ( cd $D/code && CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY $D/nist_r3/route_check_r3.py $G $D/nist_r3/r3/hmap_ext_v5zb_app_v3_phys_nistfix_r3_40mm.npz $D/route_check_r3.json ) > $D/route_check.log 2>&1
  grep -q "^ROUTES_OK" $D/route_check.log || { say "FAILED: NIST route check (route_check.log)"; exit 1; }
  ( cd $D/code && CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY $D/derive_objaudit_D.py $R3S/goal_tiles_v5zb_app_rs_v3c.json $G ) >> $D/build.log 2>&1 \
    || { say "FAILED: derive_objaudit_D (build.log)"; exit 1; }
  ( cd $D/code && CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.slab19_test $G ) > $D/tests.log 2>&1 && touch $D/TESTS_OK \
    || { say "FAILED: acp.slab19_test (tests.log)"; exit 1; }
  ( set -a; . <(cat $B/runs/M_main_1gpu/flags_M_main_v3.env $D/flags_slab19_block.env <(echo ACP_SLAB_GATE_FAIL=0) $D/flags_slab19C.env $D/flags_slab19D.env | grep -v '^#'); set +a
    cd $D/code && CUDA_VISIBLE_DEVICES= ACP_TOOLS_DIR=$D/code/tools PYTHONPATH=. nice -n 10 $PY $D/probe_slab19D.py $D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json $D/probe.json ) > $D/probe.log 2>&1
  grep -q "^PROBE_OK" $D/probe.log && touch $D/PROBE_OK || { say "FAILED: probe (probe.log)"; exit 1; }
  say "data, tests, probe ok ($(grep -c '^ok ' $D/probe.log) probe cases)"
fi
# desktop gates (flags-off parity, desktop smoke): copied here by the agent when they pass; wait up to 6 h, never stop C without them
n=0; while { [ ! -f $D/PARITY_OK ] || [ ! -f $D/SMOKE_OK_DESKTOP ]; } && [ $n -lt 360 ]; do [ -f $D/DESKTOP_FAILED ] && { say "FAILED: desktop gate ($(cat $D/DESKTOP_FAILED))"; exit 1; }; sleep 60; n=$((n + 1)); done
[ -f $D/PARITY_OK ] && [ -f $D/SMOKE_OK_DESKTOP ] || { say "FAILED: desktop gates not passed after 6 h"; exit 1; }
say "desktop gates present (PARITY_OK, SMOKE_OK_DESKTOP)"
# 2. stop slab19C after pair 35,500
P=$B/eval/pair_slab19C_1gpu_035500; n=0
while [ ! -f $P/DONE ] && [ ! -f $P/.fail ] && [ ! -f $R/slab19C_1gpu/DONE ] && [ ! -f $R/slab19C_1gpu/FAILED ] && [ $n -lt $WAIT_MIN ]; do sleep 60; n=$((n + 1)); done
say "slab19C: pair 35,500 $( [ -f $P/DONE ] && echo DONE || echo 'not done') after $n min; stopping slab19C (pairs kept)"
tmux kill-session -t slab19C_train 2>/dev/null; sleep 30; tmux kill-session -t slab19C_export 2>/dev/null
pkill -f "runs/slab19C_1gpu" 2>/dev/null; sleep 30
touch $R/slab19C_1gpu/STOPPED_FOR_D
n=0; while busy && [ $n -lt 20 ]; do sleep 30; n=$((n + 1)); done
busy && { say "FAILED: GPU still busy after stopping slab19C"; exit 1; }
say "slab19C stopped at $(python3 -c "import json;print(json.load(open('$R/slab19C_1gpu/hb.json'))['iteration'])" 2>/dev/null); GPU free"
# 3. smoke
if [ ! -f $D/SMOKE_OK ]; then
  ARM=smoke bash $D/launch_slab19D.sh || { say "FAILED smoke launch (launch.log)"; exit 1; }
  waitrun $R/slab19D_smoke_1gpu; tmux kill-session -t slab19Dsmk_train 2>/dev/null
  [ -f $R/slab19D_smoke_1gpu/DONE ] || { say "FAILED smoke run (runs/slab19D_smoke_1gpu/progress.log, train.out)"; exit 1; }
  CUDA_VISIBLE_DEVICES= SMOKE_ITER_MAX=13 $PY $D/smoke_check_D.py $R/slab19D_smoke_1gpu $D > /dev/null 2>&1
  [ -f $D/SMOKE_OK ] || { say "FAILED smoke check ($D/smoke_summary.txt)"; exit 1; }
  say "smoke ok: $(grep -E 'iter_s|planner' $D/smoke_summary.txt | tr '\n' ' ')"
  cp $R/slab19D_smoke_1gpu/cfg/labels_*.pt $D/cfg/ 2>/dev/null
fi
while busy; do sleep 60; done
ARM=run RUN_NAME=${RUN_NAME:-slab19D_1gpu} bash $D/launch_slab19D.sh || { say "FAILED run launch (launch.log)"; exit 1; }
RN=${RUN_NAME:-slab19D_1gpu}; say "launched $RN ($R/$RN)"
waitrun $R/$RN
say "run ended: $(ls $R/$RN | grep -E '^(DONE|FAILED)$')"
say "DONE"
