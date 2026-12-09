#!/bin/bash
# slab19D on acp8 (8 x RTX PRO 6000; coordinator 2026-12-06 "shift the main training run there"): cheap checks before the launch, as uid 1001:
#   sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home bash gate8.sh      (in tmux; status $E/gate8.status)
# 1. flags-off hash (acp.pq3_alt_sim_smoke hash, D code + D cfg (NIST r3) + C ckpt_034500, M_main v3 flags only, 60 steps, CPU) -> HASH8
#    (compared with the desktop's value by the agent: HASH_OK)
# 2. realism gate with the D cfg and the D flags; md5s of the files the cfg loads (must be the r3 manifest's) -> GATE8_OK
# 3. 8-rank smoke: torchrun + ops/dist_rank.sh, 96,000 envs (12,000 per GPU), replay 8,000,000, rec 12,000, probe 720, 20 iterations,
#    ACP_DIST_DEBUG=1, planner frozen (--freeze-planner) -> smoke_check8.py: no NaN / traceback on any rank, actor weight sums equal on
#    ranks 0 / 3 / 7 at every debug iteration, planner weight sum unchanged from the start checkpoint on every rank -> SMOKE8_OK
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19D8; PY=$HOME/acp_env/bin/python; ST=$E/gate8.status
CFG=$D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json; CK=$B/runs/slab19D_start/ckpt_034500.pt; MM=$B/runs/M_main_1gpu
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
[ "$(id -u)" = 1001 ] || { echo "run as uid 1001"; exit 2; }
say "gate8 start"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "FAILED: GPU busy"; exit 2; }
C=$E/code; [ -d $C ] || { cp -a $D/code $C; find $C -name __pycache__ -prune -exec rm -rf {} +; }
TH=$(cd $C && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
[ "$TH" = "$(cat $D/CODE_TREE)" ] || { say "FAILED: code tree $TH != $(cat $D/CODE_TREE)"; exit 6; }
dflags(){ echo "# slab19D flags (= launch_slab19D.sh flags())"; cat $MM/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"
  cat $D/flags_slab19C.env; echo; cat $D/flags_slab19D.env; echo; echo "ACP_POOL_WALKLOG=$1/walks.jsonl ACP_POOL_PROBE_DIR=$1/probe"; }
# 1. hash (background, CPU, NUMA node 1 cores)
mkdir -p $E/hash/probe
{ cat $MM/flags_M_main_v3.env; echo; echo "ACP_POOL_WALKLOG=$E/hash/walks.jsonl ACP_POOL_PROBE_DIR=$E/hash/probe"; } > $E/hash/flags_off.env
( ( set -a; . <(grep -v "^#" $E/hash/flags_off.env); set +a; cd $C; PYTHONPATH=$C CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 5400 nice -n 19 \
    $PY -m acp.pq3_alt_sim_smoke hash $CFG $CK 60 > $E/hash/hash8.log 2>&1 ); echo "exit $?" >> $E/hash/hash8.log; say "hash: $(tail -2 $E/hash/hash8.log | tr '\n' ' ')" ) &
# 2. realism gate + md5s
mkdir -p $E/gate/probe; dflags $E/gate > $E/gate/flags.env
$PY -c "import json,hashlib;c=json.load(open('$CFG'));m=lambda p:hashlib.md5(open(p,'rb').read()).hexdigest();G=json.load(open(c['goal_tiles']['file']))
print('cfg loads: hmap',m(c['hmap']),'hmap_phys',m(c['hmap_phys']),'app_nist walls',len(G['tile_walls']['app_nist']),hashlib.md5(json.dumps(G['tile_walls']['app_nist']).encode()).hexdigest(),'goal',m(c['goal_tiles']['file']))" > $E/gate/md5.txt
M=$(python3 -c "import json;print(' '.join(json.load(open('$D/nist_r3/r3/nist_fix_manifest_r3.json'))['out_md5'].values()))")
for h in $M; do grep -q $h $E/gate/md5.txt || { say "FAILED: cfg md5s not the r3 manifest ($h missing; $(cat $E/gate/md5.txt))"; exit 7; }; done
grep -q "goal $(cat $D/GOAL_MD5)" $E/gate/md5.txt || { say "FAILED: goal md5 != GOAL_MD5"; exit 7; }
say "$(cat $E/gate/md5.txt) = r3 manifest + GOAL_MD5"
( set -a; . <(grep -v '^#' $E/gate/flags.env); set +a; export SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
  cd $C; CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $CFG --run $E/gate > $E/gate/gate.log 2>&1 ) && { touch $E/GATE8_OK; say "realism gate ok"; } || { say "FAILED: realism gate ($E/gate/gate.log)"; wait; exit 3; }
# 3. 8-rank smoke
R=$E/smoke8; rm -rf $R; mkdir -p $R/probe $R/pool_archive; cp $CK $R/latest.pt; cp $CK $R/ckpt_start.pt; dflags $R > $R/flags.env
TA="--data $CFG --run $R --envs 96000 --iters 34520 --njmax 450 --resume --stage 3 --init $R/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 8000000 --rec-envs 12000 --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $R/hb.json --freeze-planner $R/ckpt_start.pt"
say "smoke8 start (20 iterations, 8 ranks, 96,000 envs)"
( set -a; . <(grep -v '^#' $R/flags.env); set +a; export SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true" OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_DIST_DEBUG=1
  cd $C; ACP_RANK_LOG_DIR=$R ACP_TRAIN_ARGS="$TA" timeout 3600 $HOME/acp_env/bin/torchrun --standalone --nproc_per_node 8 --no-python bash $C/ops/dist_rank.sh $PY > $R/train.out 2>&1 ); rc=$?
say "smoke8 rc $rc"
$PY $E/smoke_check8.py $R $CK > $R/smoke_check8.txt 2>&1 && { touch $E/SMOKE8_OK; say "SMOKE8 OK: $(tail -3 $R/smoke_check8.txt | tr '\n' ' ')"; } || say "FAILED smoke8: $(tail -3 $R/smoke_check8.txt | tr '\n' ' ')"
wait; say "gate8 end"
