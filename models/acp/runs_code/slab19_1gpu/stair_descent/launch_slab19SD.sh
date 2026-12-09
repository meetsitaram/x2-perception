#!/bin/bash
# slab19SD_1gpu on acp2 (2026-12-08, coordinator: "launch it as its own experiment", user-approved "build and test", not main until proven).
# A/B against slab19P2w2_8gpu: same start (runs/slab19P2b_8gpu/ckpt_038750.pt, planner + Adam), same cfg (P2w2's), same flags
# (dev/slab19P2b/flags_slab19P2w.env) + flags_slab19SD.env (the descent terms); code = dev/slab19SD/code (tree 0d35e8e0e16823a4 = P2b
# ea900a005c684136 + slab19SA overhang patch (off) + acp/stair_descent.py). 1 GPU, 12,000 envs (replay / rec / probe scaled 1/8 as the acp2
# runs). Steps: wait for the GPU (the stair-start eval of P2 38,250 is killed at KILL_AT if still running), gates, stage + re-hash, realism
# gate (run.sh), train, export watcher (pairs every 250), in-run smoke (smoke_check_SD.py after >= 32 rows; on failure: stop the run, ALERT).
# Usage (acp2, uid 1001): HOME=/var/tmp/acp2home tmux new -d -s slab19SD_chain "bash /mnt/filesystem-g4/tracks/acp/dev/slab19SD/launch_slab19SD.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; E=$B/dev/slab19SD; P2B=$B/runs/slab19P2b_8gpu; W2=$B/runs/slab19P2w2_8gpu
NAME=slab19SD_1gpu; SES=slab19SD; N=$B/runs/$NAME; PY=$HOME/acp_env/bin/python; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json
START=38750; START_CKPT=$P2B/ckpt_038750.pt; END=${END:-40500}; TREE=0d35e8e0e16823a4; KILL_AT=${KILL_AT:-2026-12-08T01:50:00Z}
ST=$E/chain.status
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
gpu_busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; }
say "chain start"
[ -x $PY ] || { say "FAILED: no venv"; exit 2; }
[ -e $N ] && { say "FAILED: $N exists"; exit 4; }
for g in TESTS_OK HASH_OK flags_slab19SD.env smoke_check_SD.py; do [ -f $E/$g ] || { say "FAILED: no $E/$g"; exit 7; }; done
[ "$(treeh $E/code)" = "$TREE" ] || { say "FAILED: dev code tree $(treeh $E/code) != $TREE"; exit 6; }
# 1. the GPU
while gpu_busy; do
  if [ "$(date -u +%s)" -ge "$(date -u -d $KILL_AT +%s)" ]; then
    P=$(pgrep -f "ss_eval.py .*ckpt_038250" | head -1)
    [ -n "$P" ] && { kill $P; say "killed the P2 38,250 stair-start eval (pid $P) at $(date -u +%FT%TZ) (coordinator: kill at 17:50 PT)"; sleep 30; }
    KILL_AT=2099-01-01T00:00:00Z
  fi
  sleep 30
done
ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "FAILED: acp.train alive"; exit 2; }
say "GPU free"
# 2. stage
IT=$(CUDA_VISIBLE_DEVICES= nice -n 10 $PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $START_CKPT 2>/dev/null)
[ "$IT" = "$START" ] || { say "FAILED: $START_CKPT iteration '$IT' != $START"; exit 4; }
TA=$(sed -E -e "s#$W2#$N#g" -e 's#--envs [^ ]+#--envs 12000#' -e 's#--replay [^ ]+#--replay 1000000#' -e 's#--rec-envs [^ ]+#--rec-envs 1500#' \
  -e 's#--probe-envs [^ ]+#--probe-envs 90#' -e 's#--iters [^ ]+#--iters '$END'#' $W2/train_args.txt)
for k in "--resume" "--run $N " "--iters $END" "--data $N/cfg/$CFG" "--heartbeat $N/hb.json" "--init $N/latest.pt" "--stage 3" "--envs 12000"; do
  echo "$TA" | grep -q -- "$k" || { say "FAILED: train args lack '$k'"; exit 5; }; done
echo "$TA" | grep -q "P2w2\|freeze-planner" && { say "FAILED: P2w2 path or frozen planner in the train args"; exit 5; }
mkdir -p $N/cfg $N/probe $N/pool_archive
cp -a $E/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
TH=$(treeh $N/code); [ "$TH" = "$TREE" ] || { say "FAILED: staged code tree $TH != $TREE"; rm -rf $N; exit 6; }
echo $TH > $N/CODE_TREE
cp $W2/cfg/$CFG $N/cfg/; cp $W2/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null; cp -p $W2/cfg/.$CFG.* $N/cfg/ 2>/dev/null
for f in approach_state.json zone_state.json; do [ -f $P2B/$f ] && cp $P2B/$f $N/; done
echo $START > $N/START_IT; echo "slab19P2b_8gpu ckpt $START (= slab19P2w2_8gpu's start)" > $N/START_PICK
cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -d" " -f1 $N/START_SHA)" = "$(sha256sum $START_CKPT | cut -d" " -f1)" ] || { say "FAILED: checkpoint copy differs"; exit 6; }
{ echo "# $NAME flags $(date -u +%FT%TZ): dev/slab19P2b/flags_slab19P2w.env (= slab19P2w2_8gpu's) + dev/slab19SD/flags_slab19SD.env; later lines win"
  cat $B/dev/slab19P2b/flags_slab19P2w.env; echo; cat $E/flags_slab19SD.env; echo
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; } > $N/flags_$SES.env
printf '%s\n' "$TA" > $N/train_args.txt
OVR=$(grep -o 'SIM_REALISM_OVERRIDE:-[^}]*' $W2/run.sh | head -1 | cut -d- -f2-)
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME (launch_slab19SD.sh, $(date -u +%FT%TZ)). One start, no auto-restart; a second start resumes from latest.pt.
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
  log "realism gate ok; train on 1 GPU -> $END (P2w2 flags + slab19SD)"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
sed -e 's#dev/slab19P2b/DISARM_EXPORT#dev/slab19SD/DISARM_EXPORT#' $B/dev/slab19P2b/export_watch_P2b_acp2.sh > $N/export_watch.sh
cp $0 $N/launch_slab19SD.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
sleep 5
tmux new-session -d -s ${SES}_export "HOME=$HOME bash $N/export_watch.sh $NAME"
say "START $NAME: from $START_CKPT (it $IT, planner + Adam), END $END, 1 GPU 12,000 envs; code $TH; flags P2w2 + slab19SD; tmux ${SES}_train + ${SES}_export"
# 3. in-run smoke
t0=$(date +%s)
while :; do
  [ -f $N/FAILED ] && { say "RUN FAILED before the smoke (progress.log / train.out)"; touch $E/ALERT_SD; exit 1; }
  n=$(grep -c . $N/metrics.jsonl 2>/dev/null || echo 0)
  r=$($PY -c "import json,sys; print(sum(1 for x in open(sys.argv[1]) if x.strip() and json.loads(x).get('it',0) > $START))" $N/metrics.jsonl 2>/dev/null || echo 0)
  [ "${r:-0}" -ge 32 ] && break
  [ $(( $(date +%s) - t0 )) -gt 7200 ] && { say "SMOKE FAILED: < 32 rows in 2 h"; tmux kill-session -t ${SES}_train; pkill -f "acp.train .*--run $N " ; touch $E/ALERT_SD; exit 1; }
  sleep 60
done
CUDA_VISIBLE_DEVICES= $PY $E/smoke_check_SD.py $N $START > $N/smoke_check_SD.txt 2>&1 \
  && { touch $E/SMOKE_SD_OK; say "SMOKE OK: $(grep -E 'dbg_sd_n|SMOKE|planner identical|last row' $N/smoke_check_SD.txt | tr '\n' ' ' | cut -c1-500)"; } \
  || { say "SMOKE FAILED: $(tail -n 1 $N/smoke_check_SD.txt) -> stopping $NAME"; tmux kill-session -t ${SES}_train; pkill -f "acp.train .*--run $N "; touch $E/ALERT_SD; exit 1; }
say "chain end (run going; exports by ${SES}_export)"
