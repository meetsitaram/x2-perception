#!/bin/bash
# slab19P2_8gpu = phase 2 on acp8, 8 GPUs (user 2026-12-06: after slab19D on 8 GPUs ends, "unfreeze and train planner first"; "start at
# 100% cleaned and let those good steps be handed over to the planner"). = launch8.sh (slab19D_8gpu) with:
#   start  START_IT = the best slab19D_8gpu pair (eval/out/slab19D/BEST, forwarded as $P/START_PICK by the desktop), runs/slab19D_8gpu/ckpt_<it>.pt
#   end    START_IT + ADD (3,000), ckpt + pairs every 250 (eval/pair_slab19P2_8gpu_<it>)
#   code   dev/slab19P2/code (CODE_TREE): slab19E code + acp/phase2.py (labels from rule-passing landings, cleanup distance, fade flag)
#   flags  slab19D_8gpu's + flags_slab19E.env + flags_slab19P2.env (planner trained, FH_MIX clean:1.0, ACP_P2=1, 4x4 face-line / level pin off)
#   train  slab19D_8gpu's train_args.txt without --freeze-planner (planner Adam 1e-4, 10 x 4,096 per iteration, Table S5), same sizes
# Refuses without GATEP2_OK, SMOKE8P2_OK, HASH_OK, DESKTOP_SMOKE_OK, LABELS_OK, slab19D_8gpu DONE, or on DESKTOP_FAILED.
# Usage (acp8): sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home START_IT=<it> [DRY=1] bash launchP2.sh
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; P=$B/dev/slab19P2; DR=$B/runs/slab19D_8gpu
DRY=${DRY:-0}; NAME=${RUN_NAME:-slab19P2_8gpu}; SES=slab19P2; W=8; ENVS=96000; START=${START_IT:?START_IT}; ADD=${ADD:-3000}; END=$((START + ADD))
N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json
START_CKPT=$DR/ckpt_$(printf %06d $START).pt
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $P/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
. $P/flagsP2.sh
[ "$(id -u)" = 1001 ] || { say "refused: run as uid 1001"; exit 2; }
[ -x $HOME/acp_env/bin/torchrun ] || { say "refused: no torchrun"; exit 2; }
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = $W ] || { say "refused: not an $W-GPU node"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
note(){ if [ "$DRY" = 1 ] && [ "${DRY_MARKERS:-1}" = 0 ]; then say "DRY note: $1"; else say "refused: $1"; exit 7; fi; }   # DRY_MARKERS=0: preview only
[ -f $DR/DONE ] || note "slab19D_8gpu not DONE"
[ -f $P/DESKTOP_FAILED ] && { say "refused: desktop check failed ($(cat $P/DESKTOP_FAILED))"; exit 7; }
for f in GATEP2_OK SMOKE8P2_OK HASH_OK DESKTOP_SMOKE_OK LABELS_OK; do [ -f $P/$f ] || note "no $P/$f"; done
[ "$(md5sum $D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "refused: goal tiles != GOAL_MD5"; exit 7; }
[ "$(md5sum < $D/cfg/$CFG)" = "$(md5sum < $DR/cfg/$CFG)" ] || { say "refused: cfg != slab19D_8gpu's"; exit 7; }
[ -f $START_CKPT ] || { say "refused: no $START_CKPT"; exit 4; }
IT=$(CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "refused: start iteration '$IT' != $START"; exit 4; }
TH=$(treeh $P/code); [ "$TH" = "$(cat $P/CODE_TREE)" ] || { say "refused: code tree $TH != CODE_TREE"; exit 6; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  for s in train export; do tmux has-session -t ${SES}_$s 2>/dev/null && { say "refused: tmux ${SES}_$s exists"; exit 2; }; done
fi
TA="$(sed -E -e "s#--freeze-planner [^ ]+##" -e "s#$DR#$N#g" -e "s#--iters [0-9]+#--iters $END#" $DR/train_args.txt | tr -s ' ' | sed 's/ $//')"
grep -q -- "--freeze-planner" <<< "$TA" && { say "refused: --freeze-planner left in the args"; exit 5; }
A1=$(sed -E -e 's#--(data|run|init|heartbeat|freeze-planner) [^ ]+##g' -e 's#--iters [0-9]+##' $DR/train_args.txt | tr -s ' ')
A2=$(echo "$TA" | sed -E -e 's#--(data|run|init|heartbeat) [^ ]+##g' -e 's#--iters [0-9]+##' | tr -s ' ')
[ "$(echo $A1)" = "$(echo $A2)" ] || { say "refused: train args differ from slab19D_8gpu's beyond paths / iters / freeze: [$A1] vs [$A2]"; exit 5; }
if [ "$DRY" = 1 ]; then flagsP2 $N > $P/flags_preview.env; say "DRY ok: $NAME from $START_CKPT (it $IT) to $END on $W GPUs, $ENVS envs; code $TH; planner TRAINED; args: $TA"; exit 0; fi
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $P/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $N/code)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $DR/cfg/$CFG $N/cfg/$CFG; cp $DR/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do [ -f $DR/$f ] && cp $DR/$f $N/; done
echo $START > $N/START_IT; cat $P/START_PICK > $N/START_PICK 2>/dev/null
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
flagsP2 $N > $N/flags_$SES.env; printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME on $W GPUs (launchP2.sh, $(date -u +%FT%TZ)). One start, no auto-restart; a second start resumes from latest.pt.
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
  log "realism gate ok; train on $W GPUs, $ENVS envs -> $END, planner trained (phase 2)"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_RANK_LOG_DIR=\$T ACP_TRAIN_ARGS="\$(cat \$T/train_args.txt)" \\
    \$HOME/acp_env/bin/torchrun --standalone --nproc_per_node $W --no-python bash \$CODE/ops/dist_rank.sh \$PY >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
# pair exports run on acp2, not here (coordinator 2026-12-07, FINDINGS X23: acp8 at load ~195 / 192 timed the handover out): the waiter
# dev/slab19P2/export_watch_P2_acp2.sh (tmux slab19P2_export_acp2 on acp2) starts exporting once $N/START_IT exists.
cp $0 $N/launchP2.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
say "START $NAME: from $START_CKPT (it $IT, $(cat $P/START_PICK 2>/dev/null)), END $END, $W GPUs, $ENVS envs; code $TH; planner TRAINED; tmux ${SES}_train; exports on acp2 (slab19P2_export_acp2)"
