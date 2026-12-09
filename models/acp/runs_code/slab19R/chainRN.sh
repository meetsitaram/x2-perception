#!/bin/bash
# slab19RN_1gpu on acp2 (user 2026-12-07 22:40 PT: "another 1x gpu node to run just the nist routes alone for a/b testing and backup").
# = slab19R (same code = slab19D tree, same data, same flags) but ACP_GOAL_FAM_W NIST routes only (flags_RN_over.env); 1 GPU, 12,000 envs
# (slab19Dpl's per-GPU sizes), planner frozen, from slab19D_8gpu ckpt_036000 (the robot pair). Chain: wait for acp8's GATER_OK (it computes
# the seen-audit cache beside the goal file) -> own realism gate -> 20-iteration smoke (smoke_check1.py) -> launch. Status $R/chainRN.status.
set -u
B=/mnt/filesystem-g4/tracks/acp; R=$B/dev/slab19R; D=$B/dev/slab19D; PY=$HOME/acp_env/bin/python; ST=$R/chainRN.status
CFGN=ft_s3_df_v5zb_app_rs_v3c_slab19R.json; CFG=$R/cfg/$CFGN; CK=$B/runs/slab19D_8gpu/ckpt_036000.pt; C=$R/code
NAME=slab19RN_1gpu; N=$B/runs/$NAME; END=${END:-39000}
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
rflags(){ cat $B/runs/slab19D_8gpu/flags_slab19D8.env; echo; cat $R/flags_RN_over.env; echo; echo "ACP_POOL_WALKLOG=$1/walks.jsonl"; echo "ACP_POOL_PROBE_DIR=$1/probe"; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
say "chainRN start"
until [ -f $R/GATER_OK ]; do grep -q "FAILED: realism" $R/gateR.status 2>/dev/null && { say "acp8 realism gate FAILED: stop"; exit 3; }; sleep 30; done
[ "$(treeh $C)" = "$(cat $D/CODE_TREE)" ] || { say "FAILED: code tree"; exit 6; }
mkdir -p $R/gateRN/probe; rflags $R/gateRN > $R/gateRN/flags.env
( set -a; . <(grep -v '^#' $R/gateRN/flags.env); set +a; export SIM_REALISM_OVERRIDE=$OVR; cd $C; CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $CFG --run $R/gateRN > $R/gateRN/gate.log 2>&1 ) \
  || { say "FAILED: RN realism gate ($R/gateRN/gate.log)"; exit 3; }
say "RN realism gate ok"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "FAILED: GPU busy"; exit 2; }
SM=$R/smoke1; [ -e $SM ] && mv $SM $R/_smoke1_old_$(date +%s); mkdir -p $SM/probe $SM/pool_archive; cp $CK $SM/latest.pt; cp $CK $SM/ckpt_start.pt; rflags $SM > $SM/flags.env
for f in approach_state.json zone_state.json; do cp $B/runs/slab19D_8gpu/$f $SM/ 2>/dev/null; done
ARGS(){ echo "--data $1 --run $2 --envs 12000 --iters $3 --njmax 450 --resume --stage 3 --init $2/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $2/hb.json --freeze-planner $2/ckpt_start.pt"; }
say "smoke1 start (20 iterations, 12,000 envs)"
( set -a; . <(grep -v '^#' $SM/flags.env); set +a; export SIM_REALISM_OVERRIDE=$OVR OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
  cd $C; timeout 5400 $PY -m acp.train $(ARGS $CFG $SM 36020) > $SM/train.out 2>&1 ); say "smoke1 rc $?"
$PY $R/smoke_check1.py $SM $CK > $SM/smoke_check1.txt 2>&1 || { say "FAILED smoke1: $(tail -3 $SM/smoke_check1.txt | tr '\n' ' ')"; exit 5; }
say "SMOKE1 OK: $(tail -4 $SM/smoke_check1.txt | tr '\n' ' ')"
[ -e $N ] && { say "refused: $N exists"; exit 4; }
mkdir -p $N/cfg $N/probe $N/pool_archive; cp -a $C $N/code; [ "$(treeh $N/code)" = "$(cat $D/CODE_TREE)" ] || { say "code copy differs"; exit 6; }
cp $CFG $N/cfg/$CFGN; cp $R/cfg/labels_$CFGN.pt $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do cp $B/runs/slab19D_8gpu/$f $N/ 2>/dev/null; done
echo 36000 > $N/START_IT; cp $CK $N/latest.pt; cp $CK $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
rflags $N > $N/flags_RN.env; ARGS $N/cfg/$CFGN $N $END > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME (chainRN.sh $(date -u +%FT%TZ)): 1 GPU, NIST routes only, from slab19D_8gpu ckpt_036000, END $END. No auto-restart.
set -u
export SIM_REALISM_OVERRIDE=$OVR
T=$N; PY=\$HOME/acp_env/bin/python
log() { echo "\$(date -u +%FT%TZ) \$*" >> \$T/progress.log; }
rm -f \$T/DONE \$T/FAILED
( set -a; . <(grep -v '^#' \$T/flags_RN.env); set +a
  env | grep -E "^ACP_|^X2_" | sort > \$T/flags_used.txt
  cd \$T/code
  \$PY -m acp.realism_gate --data \$T/cfg/$CFGN --run \$T >> \$T/gate.log 2>&1 || { log "REALISM GATE REFUSED"; touch \$T/FAILED; exit 3; }
  log "realism gate ok; train -> $END (1 GPU, 12,000 envs, NIST routes only, planner frozen)"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
tmux new-session -d -s slab19RN_train "HOME=$HOME bash $N/run.sh"
say "START $NAME from ckpt_036000, END $END (tmux slab19RN_train)"
