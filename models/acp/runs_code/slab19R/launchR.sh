#!/bin/bash
# slab19R_8gpu on acp8 (user 2026-12-07 22:28-23:00 PT): start = slab19D_8gpu ckpt_036000 (the pair on the robot; planner frozen), 8 GPUs,
# 96,000 envs, replay 8,000,000, rec 12,000, probe 720 (= slab19D_8gpu's train args, paths / END changed). Code = slab19D's tree, unchanged.
# Data = NIST split families + nist_wedge_drills + nist_station1 (cfg/goal_tiles_..._slab19R.json). Flags = slab19D_8gpu's flags file +
# flags_R_over.env (FH mix raw 0.6 / clean 0.3 / script 0.1, cleaner only on ACP_SLAB_JITTER_FAMS (no wedge family), family weights 309).
# Refuses without GATER_OK + SMOKER_OK. No export watcher on acp8 (exports / evals on other nodes). Usage: [DRY=1] bash launchR.sh (uid 1001)
set -u
B=/mnt/filesystem-g4/tracks/acp; R=$B/dev/slab19R; D=$B/dev/slab19D
DRY=${DRY:-0}; END=${END:-39000}; NAME=${RUN_NAME:-slab19R_8gpu}; SES=slab19R; W=8; ENVS=96000; START=36000
START_CKPT=$B/runs/slab19D_8gpu/ckpt_036000.pt
N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19R.json
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $R/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ "$(id -u)" = 1001 ] || { say "refused: run as uid 1001"; exit 2; }
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = $W ] || { say "refused: not an $W-GPU node"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
for f in $R/GATER_OK $R/SMOKER_OK; do [ -f $f ] || { [ "$DRY" = 1 ] && { say "DRY note: no $f yet"; continue; }; say "refused: no $f"; exit 7; }; done
[ "$(md5sum $R/cfg/goal_tiles_v5zb_app_rs_v3c_slab19R.json | cut -c1-32)" = "$(cat $R/GOAL_MD5)" ] || { say "refused: goal tiles != GOAL_MD5"; exit 7; }
IT=$(CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "refused: start iteration '$IT' != $START"; exit 4; }
TH=$(treeh $R/code); [ "$TH" = "$(cat $D/CODE_TREE)" ] || { say "refused: code tree $TH != slab19D CODE_TREE"; exit 6; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  tmux has-session -t ${SES}_train 2>/dev/null && { say "refused: tmux ${SES}_train exists"; exit 2; }
fi
TA="--data $N/cfg/$CFG --run $N --envs $ENVS --iters $END --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 8000000 --rec-envs 12000 --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json --freeze-planner $N/ckpt_start.pt"
D8=$(sed -E -e 's#--(data|run|init|heartbeat|freeze-planner) [^ ]+##g' -e 's#--iters [0-9]+##g' $B/runs/slab19D_8gpu/train_args.txt | tr -s ' ')
R8=$(echo "$TA" | sed -E -e 's#--(data|run|init|heartbeat|freeze-planner) [^ ]+##g' -e 's#--iters [0-9]+##g' | tr -s ' ')
[ "$(echo $D8)" = "$(echo $R8)" ] || { say "refused: train args differ from slab19D_8gpu's beyond paths / END: [$D8] vs [$R8]"; exit 5; }
flags(){ echo "# $NAME flags $(date -u +%FT%TZ): slab19D_8gpu/flags_slab19D8.env + dev/slab19R/flags_R_over.env (later lines win)"
  cat $B/runs/slab19D_8gpu/flags_slab19D8.env; echo; cat $R/flags_R_over.env; echo; echo "ACP_POOL_WALKLOG=$N/walks.jsonl"; echo "ACP_POOL_PROBE_DIR=$N/probe"; }
if [ "$DRY" = 1 ]; then flags > $R/flags_preview.env; say "DRY ok: $NAME from $START_CKPT (it $IT) to $END on $W GPUs, $ENVS envs; code $TH"; exit 0; fi
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $R/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $N/code)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $R/cfg/$CFG $N/cfg/$CFG; cp $R/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do [ -f $B/runs/slab19D_8gpu/$f ] && cp $B/runs/slab19D_8gpu/$f $N/; done
echo $START > $N/START_IT
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
flags > $N/flags_$SES.env; printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME on $W GPUs (launchR.sh, $(date -u +%FT%TZ)). One start, no auto-restart; a second start resumes from latest.pt.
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
cp $0 $N/launchR.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
say "START $NAME: from $START_CKPT (it $IT), END $END, $W GPUs, $ENVS envs; code $TH; planner frozen; tmux ${SES}_train"
