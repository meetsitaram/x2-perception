#!/bin/bash
# launchP2w.sh = launchP2b.sh with SRC_RUN (checkpoint / state source run), END, FLAGS_FILE + FLAGS_RUN (the flags file and the run whose
# paths it carries) as required overrides; no PLAIN. Used for slab19P2w_8gpu (user 2026-12-07 "lets bring fair share back. right now";
# "start right now from whatever best checkpoint we have") and its fallback slab19P2c_8gpu (P2b's flags unchanged).
# (header of launchP2b.sh:) slab19P2b_8gpu = phase 2 continued with the stair alignment (user 2026-12-07 via the coordinator: "Yes, restart P2"). = slab19P2_8gpu's
# exact recipe (its run dir's cfg, train args, flags file, zone / approach state, walk log, pool archive) from ITS OWN checkpoint
# (planner + planner Adam state in the checkpoint; resumed as latest.pt, so no --popt-reset applies), END 39,000, + code
# dev/slab19P2b/code (= dev/slab19P2/code + acp/stair_align.py and its hooks in env.py / pad_routes.py) + flags_slab19SA.env + ACP_DIST_DEBUG=1
# (prints [dbg] rank sums for the smoke check; no effect on training).
# PLAIN=1: the fallback = plain P2 (dev/slab19P2/code, P2 flags only) from the same checkpoint, RUN_NAME slab19P2c_8gpu.
# Usage (acp8): sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home START_IT=<it> [DRY=1] [PLAIN=1] bash launchP2b.sh
set -u
B=/mnt/filesystem-g4/tracks/acp; P=${STAGE_DIR:-$B/dev/slab19P2b}; P2=$B/dev/slab19P2; PR=$B/runs/${SRC_RUN:-slab19P2_8gpu}
DRY=${DRY:-0}; PLAIN=${PLAIN:-0}; W=8; START=${START_IT:?START_IT}; END=${END:?END}; FLAGS_FILE=${FLAGS_FILE:?FLAGS_FILE}; FLAGS_RUN=${FLAGS_RUN:?FLAGS_RUN}
if [ "$PLAIN" = 1 ]; then echo "PLAIN not used by launchP2w.sh"; exit 2
else NAME=${RUN_NAME:?RUN_NAME}; SES=${NAME%_8gpu}; CODE=$P/code; TREE=$(cat $P/CODE_TREE); fi
N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json
START_CKPT=$PR/ckpt_$(printf %06d $START).pt
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $P/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ "$(id -u)" = 1001 ] || { say "refused: run as uid 1001"; exit 2; }
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = $W ] || { say "refused: not an $W-GPU node"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
[ "$PLAIN" = 1 ] || for f in HASH_SA_OK STAGE_OK; do [ -f $P/$f ] || { say "refused: no $P/$f"; exit 7; }; done
[ -f $START_CKPT ] || { say "refused: no $START_CKPT"; exit 4; }
IT=$(CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; c=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(int(c.get('it', -1)), c.get('planner') is not None, c.get('popt') is not None)" $START_CKPT 2>/dev/null)
[ "$IT" = "$START True True" ] || { say "refused: start checkpoint '$IT' != '$START True True' (it, planner, planner Adam)"; exit 4; }
[ "$(treeh $CODE)" = "$TREE" ] || { say "refused: code tree != $TREE"; exit 6; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  tmux has-session -t ${SES}_train 2>/dev/null && { say "refused: tmux ${SES}_train exists"; exit 2; }
fi
TA="$(sed -E -e "s#$PR#$N#g" -e "s#--iters [0-9]+#--iters $END#" $PR/train_args.txt)"
grep -q -- "--iters $END" <<< "$TA" || { say "refused: args do not end at $END"; exit 5; }
grep -qE -- "--freeze-planner|--popt-reset" <<< "$TA" && { say "refused: freeze / popt-reset in the args"; exit 5; }
[ "$(sed -E -e "s#$PR##g" -e "s#--iters [0-9]+##" $PR/train_args.txt)" = "$(sed -E -e "s#$N##g" -e "s#--iters [0-9]+##" <<< "$TA")" ] || { say "refused: args differ beyond the run path / iters"; exit 5; }
mkflags(){ echo "# $NAME flags $(date -u +%FT%TZ): $FLAGS_FILE (run paths $FLAGS_RUN -> $N)"; sed -e "s#$B/runs/$FLAGS_RUN#$N#g" $FLAGS_FILE; }
if [ "$DRY" = 1 ]; then mkflags > $P/flags_preview_$NAME.env; say "DRY ok: $NAME from $START_CKPT (it $START, planner + Adam) to $END; code $TREE; args: $TA"; exit 0; fi
mkdir -p $N/cfg $N/probe
cp -a $CODE $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $N/code)" = "$TREE" ] || { say "code copy differs; aborted"; exit 6; }
cp $PR/cfg/$CFG $N/cfg/$CFG; cp $PR/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null
[ "$(md5sum < $N/cfg/$CFG)" = "$(md5sum < $PR/cfg/$CFG)" ] || { say "cfg copy differs; aborted"; exit 6; }
for f in approach_state.json zone_state.json walks.jsonl; do [ -f $PR/$f ] && cp $PR/$f $N/; done
[ -d $PR/pool_archive ] && cp -a $PR/pool_archive $N/pool_archive
echo $START > $N/START_IT; echo "slab19P2_8gpu ckpt $START" > $N/START_PICK
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
mkflags > $N/flags_$SES.env; printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME on $W GPUs (launchP2b.sh, $(date -u +%FT%TZ)). One start, no auto-restart; a second start resumes from latest.pt.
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
  log "realism gate ok; train on $W GPUs -> $END, planner trained (phase 2)$( [ "$PLAIN" = 1 ] || echo ' + stair alignment (slab19SA)')"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_RANK_LOG_DIR=\$T ACP_TRAIN_ARGS="\$(cat \$T/train_args.txt)" \\
    \$HOME/acp_env/bin/torchrun --standalone --nproc_per_node $W --no-python bash \$CODE/ops/dist_rank.sh \$PY >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
cp $0 $N/launchP2b.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
say "START $NAME: from $START_CKPT (it $START, planner + Adam), flags $FLAGS_FILE, END $END, $W GPUs; code $TREE; tmux ${SES}_train; exports on acp2"
