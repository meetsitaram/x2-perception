#!/bin/bash
# slab19W on acp2 (2026-12-07; kit README "slab19W") = the slab19E launcher with: code + flags + gates from dev/slab19W, data dev/slab19W/cfg
# (= dev/slab19D/cfg NIST r3 goal tiles + wedge_turn, built by the chain: GOAL_MD5_W = the desktop build; NEW goal file, so the realism
# gate computes its own seen / solid audits; the object audit is derived like D's), start = slab19D_8gpu ckpt_036000 (BEST pair) copied to
# runs/slab19W_start/ (START_INFO in dev/slab19W), run names slab19W_1gpu / slab19W_smoke_1gpu, END = START + 2,000,
# flags = M_main v3 + block + ACP_SLAB_GATE_FAIL=0 + C + D + E (dev/slab19E flags) + flags_slab19W.env (later lines win).
# Refuses without (dev/slab19W) TESTS_OK / ROUTES_OK / HASH_OK / PROBE_W_OK / W_SIMSMOKE_OK, the reward tables D and W, the cfg, the goal md5,
# the code tree.  ARM=smoke 20 iterations -> runs/slab19W_smoke_1gpu;  ARM=run -> runs/slab19W_1gpu + export watcher (eval/pair_slab19W_1gpu_<it>)
# Usage (acp2): HOME=$NODE_HOME ARM=smoke|run [DRY=1] bash launch_slab19W.sh
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19W; ES=$B/dev/slab19E; MM=$B/runs/M_main_1gpu; . $E/START_INFO   # START=<it> START_CKPT=<path>; LEN
DRY=${DRY:-0}; LEN=${LEN:-3000}
case "${ARM:-}" in run) NAME=${RUN_NAME:-slab19W_1gpu}; SES=slab19W; END=${END:-$((START + 2000))};; smoke) NAME=slab19W_smoke_1gpu; SES=slab19Wsmk; END=$((START + ${SMOKE_IT:-20}));;
  *) echo "ARM=smoke|run"; exit 2;; esac
N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D_W.json; GF=goal_tiles_v5zb_app_rs_v3c_slab19D_W.json
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"   # main run's speed override + strike perturbation / release on
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $E/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ -x $PY ] || { say "refused: no venv"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
for g in TESTS_OK ROUTES_OK HASH_OK PROBE_W_OK W_SIMSMOKE_OK; do [ -f $E/$g ] || { say "refused: no $E/$g"; exit 7; }; done
$PY $D/reward_table_D.py $D/flags_slab19D.env > $E/reward_table_D.txt 2>&1 || { say "refused: reward table D ($E/reward_table_D.txt)"; exit 7; }
( cd $E && $PY $E/reward_table_W.py $E/flags_W_all.env > $E/reward_table_W.txt 2>&1 ) || { say "refused: reward table W ($E/reward_table_W.txt)"; exit 7; }
[ -f $E/cfg/$CFG ] || { say "refused: no $E/cfg/$CFG (chain step: tools/build_wedge_turn.py)"; exit 7; }
[ "$(md5sum $E/cfg/$GF | cut -c1-32)" = "$(cat $E/GOAL_MD5_W)" ] || { say "refused: goal tiles differ from the desktop build (GOAL_MD5_W)"; exit 7; }
[ "$ARM" = smoke ] || [ -f $E/SMOKE_OK ] || { say "refused: no $E/SMOKE_OK"; exit 7; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  for s in train export; do tmux has-session -t ${SES}_$s 2>/dev/null && { say "refused: tmux ${SES}_$s exists"; exit 2; }; done
fi
IT=$(CUDA_VISIBLE_DEVICES= nice -n 10 $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "refused: $START_CKPT iteration '$IT' != $START"; exit 4; }
TH=$(treeh $E/code); [ "$TH" = "$(cat $E/CODE_TREE)" ] || { say "refused: code tree $TH != CODE_TREE $(cat $E/CODE_TREE)"; exit 6; }
TA=$(sed -E -e 's#--data [^ ]+#--data '$N/cfg/$CFG'#' -e 's#--run [^ ]+#--run '$N'#' -e 's#--iters [^ ]+#--iters '$END'#' \
  -e 's#--heartbeat [^ ]+#--heartbeat '$N/hb.json'#' $MM/train_args.txt)" --freeze-planner $N/ckpt_start.pt"
for k in "--resume" "--run $N " "--iters $END" "--data $N/cfg/$CFG" "--heartbeat $N/hb.json" "--freeze-planner $N/ckpt_start.pt" "--stage 3"; do
  echo "$TA" | grep -q -- "$k" || { say "refused: train args lack '$k'"; exit 5; }; done
echo "$TA" | grep -q "M_main" && { say "refused: old run path in the train args"; exit 5; }
flags(){ echo "# $NAME flags $(date -u +%FT%TZ): M_main v3 + slab19 block + GATE_FAIL=0 + C + D + E + W (later lines win)"
  cat $MM/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo; cat $D/flags_slab19D.env; echo; cat $ES/flags_slab19E.env; echo
  cat $E/flags_slab19W.env; echo
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; }
if [ "$DRY" = 1 ]; then flags > $E/flags_preview_$NAME.env; say "DRY ok: $NAME from $START_CKPT (it $IT) to $END; code $TH; args: $TA"; exit 0; fi
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $E/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $N/code)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $E/cfg/$CFG $N/cfg/$CFG; cp $E/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null; cp -p $E/cfg/.$CFG.solid_audit.*.json $N/cfg/ 2>/dev/null   # the goal file stays in $E/cfg (absolute path in the cfg)
for f in approach_state.json zone_state.json; do [ -f $(dirname $START_CKPT)/$f ] && cp $(dirname $START_CKPT)/$f $N/; done
echo $START > $N/START_IT
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -d" " -f1 $N/START_SHA)" = "$(sha256sum $START_CKPT | cut -d" " -f1)" ] || { say "checkpoint copy differs; aborted"; exit 6; }
flags > $N/flags_$SES.env
printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME (launch_slab19W.sh, $(date -u +%FT%TZ)). One start, no auto-restart.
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
  log "realism gate ok; train -> $END (flags \$(basename \$FLAGS))"
  \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
sed -e "s#M_main_1gpu#$NAME#g" -e "s/% 500)/% 250)/g" $MM/export_watch.sh > $N/export_watch.sh   # pairs every 250 (coordinator)
cp $0 $N/launch_slab19W.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
if [ "$ARM" = run ]; then
  sleep 5
  tmux new-session -d -s ${SES}_export "HOME=$HOME HANDOVER_TIMEOUT=7200 bash $N/export_watch.sh"
fi
say "START $NAME: from $START_CKPT (it $IT), END $END; code $TH; planner frozen at ckpt_start.pt; tmux ${SES}_train (+ ${SES}_export for ARM=run)"
