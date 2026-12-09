#!/bin/bash
# slab19D on acp8, 8 GPUs (coordinator 2026-12-06, user "I got the 8x node up and running. Shift the main training run there"). = launch_slab19D.sh
# (acp2) with: run runs/slab19D_8gpu, torchrun --standalone --nproc_per_node 8 + ops/dist_rank.sh (ACP_DIST=1), --envs 96000 (12,000 per
# GPU = the 1-GPU size per rank), --replay 8000000, --rec-envs 12000, --probe-envs 720 (the trainer divides each by 8); no LR scaling (the
# adaptive-KL rule as on 1 GPU; expect a lower KL); planner frozen on every rank (--freeze-planner ckpt_start.pt; smoke8 checked the sums).
# Same code (CODE_TREE), data (NIST r3 cfg, GOAL_MD5), flags (M_main v3 + slab19 block + GATE_FAIL=0 + C + D), start C ckpt_034500 (75a244a9),
# END 37,500, ckpt every 250, pairs every 250 (eval/pair_slab19D_8gpu_<it>). Family pattern runs over the global env index (env.setup_goals),
# so the family shares equal the 1-GPU run's; per-env levels of the 12,000-env checkpoint are re-mapped per family by train.py.
# Refuses without D/{TESTS_OK,PROBE_OK} and E/{PARITY_OK,SMOKE_OK_DESKTOP,HASH_OK,GATE8_OK,SMOKE8_OK}.
# Usage (acp8): sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home [DRY=1] bash launch8.sh
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19D8; MM=$B/runs/M_main_1gpu; . $D/START_INFO
DRY=${DRY:-0}; END=${END:-37500}; NAME=${RUN_NAME:-slab19D_8gpu}; SES=slab19D8; W=8; ENVS=96000
N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $E/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ "$(id -u)" = 1001 ] || { say "refused: run as uid 1001"; exit 2; }
[ -x $HOME/acp_env/bin/torchrun ] || { say "refused: no torchrun"; exit 2; }
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = $W ] || { say "refused: not an $W-GPU node"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
[ -f $E/DESKTOP_FAILED ] && { say "refused: desktop smoke failed"; exit 7; }
for f in $D/TESTS_OK $D/PROBE_OK $E/PARITY_OK $E/GATE8_OK $E/SMOKE8_OK; do [ -f $f ] || { [ "$DRY" = 1 ] && [ "${DRY_MARKERS:-0}" = 0 ] && { say "DRY note: no $f yet"; continue; }; say "refused: no $f"; exit 7; }; done
$PY $D/reward_table_D.py $D/flags_slab19D.env > $E/reward_table_D.txt 2>&1 || { say "refused: reward table"; exit 7; }
[ "$(md5sum $D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "refused: goal tiles != GOAL_MD5"; exit 7; }
[ "$(sha256sum $START_CKPT | cut -c1-8)" = 75a244a9 ] || { say "refused: start ckpt sha"; exit 4; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  for s in train export; do tmux has-session -t ${SES}_$s 2>/dev/null && { say "refused: tmux ${SES}_$s exists"; exit 2; }; done
fi
IT=$(CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "refused: start iteration '$IT' != $START"; exit 4; }
TH=$(treeh $D/code); [ "$TH" = "$(cat $D/CODE_TREE)" ] || { say "refused: code tree $TH != CODE_TREE"; exit 6; }
TA="--data $N/cfg/$CFG --run $N --envs $ENVS --iters $END --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 8000000 --rec-envs 12000 --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json --freeze-planner $N/ckpt_start.pt"
# the 1-GPU D args are M_main's with these paths; check nothing else differs
M1=$(sed -E -e 's#--(data|run|init|heartbeat) [^ ]+##g' -e 's#--(envs|iters|replay|rec-envs|probe-envs) [0-9]+##g' $MM/train_args.txt | tr -s ' ')
M8=$(echo "$TA" | sed -E -e 's#--(data|run|init|heartbeat|freeze-planner) [^ ]+##g' -e 's#--(envs|iters|replay|rec-envs|probe-envs) [0-9]+##g' | tr -s ' ')
[ "$(echo $M1)" = "$(echo $M8)" ] || { say "refused: train args differ from M_main's beyond paths / sizes: [$M1] vs [$M8]"; exit 5; }
flags(){ echo "# $NAME flags $(date -u +%FT%TZ): M_main v3 + slab19 block + ACP_SLAB_GATE_FAIL=0 + C + D (later lines win) = slab19D_1gpu's"
  cat $MM/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo; cat $D/flags_slab19D.env; echo
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; }
if [ "$DRY" = 1 ]; then flags > $E/flags_preview.env; say "DRY ok: $NAME from $START_CKPT (it $IT) to $END on $W GPUs, $ENVS envs; code $TH; args: $TA"; exit 0; fi
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $D/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $N/code)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $D/cfg/$CFG $N/cfg/$CFG; cp $D/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do [ -f $(dirname $START_CKPT)/$f ] && cp $(dirname $START_CKPT)/$f $N/; done
echo $START > $N/START_IT
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
flags > $N/flags_$SES.env; printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME on $W GPUs (launch8.sh, $(date -u +%FT%TZ)). One start, no auto-restart; a second start resumes from latest.pt.
set -u
export SIM_REALISM_OVERRIDE=\${SIM_REALISM_OVERRIDE:-$OVR}
T=$N; CODE=\$T/code; PY=\$HOME/acp_env/bin/python; FLAGS=\${FLAGS:-\$T/flags_$SES.env}
log() { echo "\$(date -u +%FT%TZ) \$*" >> \$T/progress.log; }
if [ ! -f \$T/.started ]; then
  [ "\$(sha256sum \$T/latest.pt | cut -d" " -f1)" = "\$(cut -d" " -f1 \$T/START_SHA)" ] || { log "latest.pt sha256 != START_SHA: refused"; touch \$T/FAILED; exit 4; }
  date -u +%FT%TZ > \$T/.started
fi
rm -f \$T/DONE \$T/FAILED
( set -a; . <(grep -v '^#' \$FLAGS); set +a
  env | grep -E "^ACP_|^X2_" | sort > \$T/flags_used.txt; echo "\$FLAGS" > \$T/flags_file_used.txt
  cd \$CODE
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then log "GPU busy: refused"; touch \$T/FAILED; exit 2; fi
  \$PY -m acp.realism_gate --data \$T/cfg/$CFG --run \$T >> \$T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch \$T/FAILED; exit 3; }
  log "realism gate ok; train on $W GPUs, $ENVS envs -> $END"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_RANK_LOG_DIR=\$T ACP_TRAIN_ARGS="\$(cat \$T/train_args.txt)" \\
    \$HOME/acp_env/bin/torchrun --standalone --nproc_per_node $W --no-python bash \$CODE/ops/dist_rank.sh \$PY >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
sed -e "s#M_main_1gpu#$NAME#g" -e "s/% 500)/% 250)/g" $MM/export_watch.sh > $N/export_watch.sh
cp $0 $N/launch8.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
sleep 5
tmux new-session -d -s ${SES}_export "HOME=$HOME HANDOVER_TIMEOUT=7200 bash $N/export_watch.sh"
say "START $NAME: from $START_CKPT (it $IT), END $END, $W GPUs, $ENVS envs; code $TH; planner frozen; tmux ${SES}_train + ${SES}_export"
