#!/bin/bash
# slab19WALL2 (2026-12-08; rebased on the main run slab19P2w2: P2r code = P2b ea900a00 + route-seen cache, + the wall tree) = slab19WALL (2026-12-07): the wall experiment, kept OUT of the main run (user: "add it as its own experiment and dont mix that to main until
# proven"). Code = dev/slab19P2r/code (P2b + route-seen cache) + the wall files (tall walls in the per-route maps, wall label, wall term with
# margins / arms / label, wall-cover launch gate); data = the main run's cfg (cfg/); flags = the main run's resolved flags
# (flags_main_P2b.env) + flags_slab19WALL.env (ARM=wall) or nothing more (ARM=control: the same code with every wall switch off = the
# main recipe on 1 GPU, so wall vs control differ only in the wall flags). 1 GPU, 12,000 envs (acp2), planner trained as in main.
#   ARM=wall|control MODE=smoke|run [START_CKPT=... START=...] [END=...] [DRY=1] bash launch_slab19WALL.sh
# Default start: the main run's start checkpoint (slab19P2_8gpu ckpt_038250, it 38,250); give START_CKPT / START for another.
# Refuses without TESTS_OK, CODE_TREE match, the cfg, a free GPU. MODE=smoke = 20 iterations into runs/slab19WALL_<arm>_smoke
# (then python smoke_check_WALL.py <run>). Proof bar before anything goes to main: README_slab19WALL.md.
set -u
B=/mnt/filesystem-g4/tracks/acp; E=$B/dev/slab19WALL2; DRY=${DRY:-0}
START_CKPT=${START_CKPT:-$B/runs/slab19P2b_8gpu/ckpt_038750.pt}; START=${START:-38750}   # = the main run slab19P2w2's start (planner + Adam)
ARM=${ARM:-}; MODE=${MODE:-}
case "$ARM" in wall|control) ;; *) echo "ARM=wall|control"; exit 2;; esac
case "$MODE" in run) NAME=slab19WALL_${ARM}_1gpu; END=${END:-40500};; smoke) NAME=slab19WALL_${ARM}_smoke; END=$((START + 20));;
  *) echo "MODE=smoke|run"; exit 2;; esac
SES=${NAME%_1gpu}; N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$(date -u +%FT%TZ) [$NAME] $*" >> $E/launch.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ -x $PY ] || { say "refused: no venv"; exit 2; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
[ -f $E/TESTS_OK ] || { say "refused: no $E/TESTS_OK (acp.wall_term_test, acp.slab19_test, acp.realism_gate_test)"; exit 7; }
# no separate smoke launch (coordinator 2026-12-08): the run's first 32 rows are the smoke (smoke_watch_WALL.sh)
[ -f $E/cfg/$CFG ] || { say "refused: no $E/cfg/$CFG"; exit 7; }
TH=$(treeh $E/code); [ "$TH" = "$(cat $E/CODE_TREE)" ] || { say "refused: code tree $TH != CODE_TREE $(cat $E/CODE_TREE)"; exit 6; }
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train|[t]orchrun" && { say "refused: a training job is alive"; exit 2; }
  for s in train export; do tmux has-session -t ${SES}_$s 2>/dev/null && { say "refused: tmux ${SES}_$s exists"; exit 2; }; done
fi
IT=$(CUDA_VISIBLE_DEVICES= nice -n 10 $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "refused: $START_CKPT iteration '$IT' != $START"; exit 4; }
# the main run's train args, made 1-GPU (as slab19WP_1gpu: 12,000 envs, replay 1 M, 1,500 recorded envs, 90 probe envs)
TA=$(sed -E -e 's#--data [^ ]+#--data '$N/cfg/$CFG'#' -e 's#--run [^ ]+#--run '$N'#' -e 's#--iters [^ ]+#--iters '$END'#' \
  -e 's#--heartbeat [^ ]+#--heartbeat '$N/hb.json'#' -e 's#--init [^ ]+#--init '$N/latest.pt'#' -e 's#--envs [^ ]+#--envs 12000#' \
  -e 's#--replay [^ ]+#--replay 1000000#' -e 's#--rec-envs [^ ]+#--rec-envs 1500#' -e 's#--probe-envs [^ ]+#--probe-envs 90#' $E/train_args_main.txt)
for k in "--resume" "--run $N " "--iters $END" "--data $N/cfg/$CFG" "--heartbeat $N/hb.json" "--envs 12000" "--stage 3"; do
  echo "$TA" | grep -q -- "$k" || { say "refused: train args lack '$k'"; exit 5; }; done
echo "$TA" | grep -q "slab19P2w2_8gpu" && { say "refused: main run path in the train args"; exit 5; }
flags(){ echo "# $NAME flags $(date -u +%FT%TZ): main run (slab19P2w2_8gpu) flags dev/slab19P2b/flags_slab19P2w.env + (wall arm) flags_slab19WALL.env; later lines win"
  cat $E/flags_main_P2w.env; echo
  [ "$ARM" = wall ] && { cat $E/flags_slab19WALL.env; echo; }
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; }
if [ "$DRY" = 1 ]; then flags > $E/flags_preview_$NAME.env; say "DRY ok: $NAME from $START_CKPT (it $IT) to $END; code $TH; args: $TA"; exit 0; fi
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $E/code $N/code
[ "$(treeh $N/code)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $E/cfg/$CFG $N/cfg/$CFG; cp $E/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null; cp -p $E/cfg/.$CFG.solid_audit.*.json $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do [ -f $(dirname $START_CKPT)/$f ] && cp $(dirname $START_CKPT)/$f $N/; done
echo $START > $N/START_IT
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -d" " -f1 $N/START_SHA)" = "$(sha256sum $START_CKPT | cut -d" " -f1)" ] || { say "checkpoint copy differs; aborted"; exit 6; }
flags > $N/flags_$SES.env
printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME (launch_slab19WALL.sh, $(date -u +%FT%TZ)). One start, no auto-restart.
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
  log "realism gate ok (wall cover included); train -> $END (flags \$(basename \$FLAGS))"
  \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
sed -e "s#M_main_1gpu#$NAME#g" -e "s/% 500)/% 250)/g" $B/runs/M_main_1gpu/export_watch.sh > $N/export_watch.sh   # pairs every 250 -> eval/pair_<run>_<it>
cp $0 $N/launch_slab19WALL.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
tmux new-session -d -s ${SES}_smoke "HOME=$HOME bash $E/smoke_watch_WALL.sh $N $ARM"
sleep 5; tmux new-session -d -s ${SES}_export "HOME=$HOME HANDOVER_TIMEOUT=7200 bash $N/export_watch.sh"
say "START $NAME: from $START_CKPT (it $IT), END $END; code $TH; tmux ${SES}_train + ${SES}_smoke + ${SES}_export (pairs every 250)"
