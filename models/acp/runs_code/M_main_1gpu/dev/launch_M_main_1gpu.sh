#!/bin/bash
# M_main_1gpu (2026-12-04, user ~14:25 UTC: "do those three as you recommend"): the main run (runs/T_anchor_1gpu, acp2, one GPU) continued in
# a NEW folder on the SAME node with (a) the apparatus tiles and (b) the ramp-standing routes added; (c) the recipe (flags_T_anchor.env)
# unchanged. The 8-GPU node did not start (33 failed starts), so this is the 1-GPU form of dev/acp8_setup/move_main_app.sh (that script
# is kept untouched for a later move). Differences from T_anchor_1gpu, all checked below:
#   1. data cfg ft_s3_df_v5zb_app_rs.json: differs from ft_s3_df_v5zb_nh_ns.json ONLY in goal_tiles.file (goal_tiles_v5zb_app_rs.json,
#      sha 98fed146), hmap / hmap_phys (apparatus rasters, scan 93633c2b) and wall_slots 512 -> 768.
#   2. ACP_GOAL_FAM_W: the 20 families at 2, ext_app_ours / ext_app_nist at 8, ext_rs_slopes / ext_rs_wedges at 2 (one block appended).
#   3. code: the run's tree + ONLY tools/audit_objects.py from dev/app_tiles_gate (acp/ byte-identical).
# Train line: T_anchor_1gpu's, only --data / --run / --heartbeat / --iters replaced (12,000 envs, replay, rec, probe unchanged).
# Realism gate required, in run.sh, with the main run's SIM_REALISM_OVERRIDE. Refuses unless the 1-GPU trainer has exited.
# Usage (acp2): env HOME=/var/tmp/acp2home [DRY=1] [ST_END=36000] bash launch_M_main_1gpu.sh
# Stop: TERM the acp.train pid (ps -eo pid,cmd | grep -E "python -m [a]cp\.train"), reason into progress.log, then the M_main_* tmux sessions.
set -u
B=/mnt/filesystem-g4/tracks/acp; SRC=${SRC:-$B/runs/T_anchor_1gpu}; NAME=${NAME:-M_main_1gpu}; SES=${SES:-M_main}; N=$B/runs/$NAME
ENVS=${ENVS:-12000}; END=${ST_END:-36000}; PY=$HOME/acp_env/bin/python; DRY=${DRY:-0}
GD=$B/dev/app_tiles_gate; RG=$B/dev/ramp_stand_gate; AUD=$GD/code/tools/audit_objects.py; DATA=ft_s3_df_v5zb_app_rs.json; CFGSRC=$B/data/cfg/$DATA
GOALF=$B/data/goals/goal_tiles_v5zb_app_rs.json
LAB=${LAB:-$B/dev/m_main_1gpu/cfg/labels_$DATA.pt}   # label cache built and loaded under the new cfg name by the preflight
APP_W=${APP_W:-8}; BASE_W=${BASE_W:-2}; RS_W=${RS_W:-2}
say(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ -x $PY ] || { say "refused: no venv in $HOME/acp_env"; exit 2; }
[ -f $SRC/latest.pt ] && [ -f $SRC/.started ] && [ -f $SRC/run.sh ] && [ -d $SRC/code ] && [ -d $SRC/cfg ] || { say "refused: $SRC is not a started run"; exit 4; }
FL=$(cat $SRC/flags_file_used.txt 2>/dev/null); [ -f "$FL" ] || { say "refused: no flags file recorded in $SRC/flags_file_used.txt"; exit 4; }
[ -e $N ] && { say "refused: $N exists"; exit 4; }
STOPPED=$(awk '/realism gate ok/{s=0} /train exit/{s=1} END{print s+0}' $SRC/progress.log)
if [ "$DRY" != 1 ]; then
  [ "$STOPPED" = 1 ] || { say "refused: the trainer of $SRC has not exited"; exit 2; }
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "refused: GPU busy"; exit 2; }
  ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
  for s in train export gait100 gs100; do tmux has-session -t ${SES}_$s 2>/dev/null && { say "refused: tmux ${SES}_$s exists"; exit 2; }; done
fi
[ -f $GD/DONE ] && tail -1 $GD/gate.log | grep -q "^EXIT 0$" || { say "refused: dev/app_tiles_gate has not passed"; exit 7; }
[ -f $RG/DONE ] && tail -1 $RG/gate.log | grep -q "^EXIT 0$" || { say "refused: dev/ramp_stand_gate has not passed"; exit 7; }
sha256sum $B/data/clips/hmap_ext_v5zb_app_40mm.npz | grep -q "^93633c2b" || { say "refused: scan raster is not the fixed one (93633c2b)"; exit 7; }
sha256sum $GOALF | grep -q "^98fed146" || { say "refused: goal file is not 98fed146"; exit 7; }
[ -f $GOALF.app_solid_audit.json ] || { say "refused: no solid / slope stamp beside the goal file"; exit 7; }
[ -f $CFGSRC ] && [ -f $AUD ] || { say "refused: $CFGSRC or $AUD missing"; exit 7; }
TL=$(grep -- "-m acp.train" $SRC/run.sh | head -1 | sed -e 's/.*-m acp.train //' -e 's/ *>>.*//')
ODATA=$(echo "$TL" | grep -o -- "--data [^ ]*" | cut -d" " -f2 | xargs basename)
[ -f $SRC/cfg/$ODATA ] || { say "refused: cfg $ODATA not in $SRC/cfg"; exit 5; }
CD=$($PY - $SRC/cfg/$ODATA $CFGSRC <<'PYE'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
def flat(d, p=""):
    o = {}
    for k, v in d.items():
        o.update(flat(v, p + k + ".")) if isinstance(v, dict) else o.__setitem__(p + k, v)
    return o
fa, fb = flat(a), flat(b)
diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
ok = diff == ["goal_tiles.file", "hmap", "hmap_phys", "wall_slots"] and fb["wall_slots"] == 768 and fb["goal_tiles.file"].endswith("goal_tiles_v5zb_app_rs.json") \
     and fb["hmap"] == "hmap_ext_v5zb_app_40mm.npz" and fb["hmap_phys"] == "hmap_ext_v5zb_app_phys_40mm.npz"
print(("OK " if ok else "BAD ") + ",".join(diff))
PYE
)
case "$CD" in OK*) ;; *) say "refused: data cfg differs from the main run's in more than the apparatus keys: $CD"; exit 7;; esac
TH=$(treeh $SRC/code); AH=$(treeh $SRC/code/acp)
if [ "$DRY" = 1 ]; then CT=$(mktemp -d)/code; else mkdir -p $N/probe; CT=$N/code; fi
cp -a $SRC/code $CT; find $CT -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $CT)" = "$TH" ] || { say "code copy differs; aborted"; exit 6; }
cp $AUD $CT/tools/audit_objects.py
NTH=$(treeh $CT); NAH=$(treeh $CT/acp); CDIFF=$(diff -rq -x __pycache__ $SRC/code $CT | sed "s#$SRC/code/##;s# and .*##;s#^Files ##" | xargs)
[ "$NAH" = "$AH" ] && [ "$CDIFF" = "tools/audit_objects.py" ] || { say "refused: code differs in more than tools/audit_objects.py (acp $AH -> $NAH; files: $CDIFF)"; exit 6; }
[ "$DRY" = 1 ] && rm -rf $(dirname $CT)
IT=$($PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $SRC/latest.pt 2>/dev/null)
[ -n "$IT" ] && [ "$IT" -gt 0 ] && [ "$IT" -lt $END ] || { say "refused: latest.pt iteration '$IT' unreadable or >= END $END"; exit 4; }
TA=$(echo "$TL" | sed -E -e 's#--data [^ ]+#--data '$N/cfg/$DATA'#' -e 's#--run [^ ]+#--run '$N'#' -e 's#--envs [0-9]+#--envs '$ENVS'#' -e 's#--iters [^ ]+#--iters '$END'#' \
  -e 's#--heartbeat [^ ]+#--heartbeat '$N/hb.json'#' -e 's#\$FT#'$B/runs/finetune_ft1'#g')
for k in "--envs $ENVS" "--replay 1000000" "--rec-envs 1500" "--probe-envs 90" "--run $N " "--resume" "--iters $END" "--data $N/cfg/$DATA" "--heartbeat $N/hb.json"; do echo "$TA" | grep -q -- "$k" || { say "refused: could not build the train arguments ($k missing): $TA"; exit 5; }; done
echo "$TA" | grep -q '\$\|T_anchor' && { say "refused: unresolved variable or old run path in the train arguments: $TA"; exit 5; }
OVR=$(grep -o 'SIM_REALISM_OVERRIDE:-[^}]*' $SRC/run.sh | head -1 | cut -d- -f2)
OFW=$(grep -v '^#' $FL | grep -o 'ACP_GOAL_FAM_W=[^ ]*' | tail -1 | cut -d= -f2)
echo "$OFW" | tr , '\n' | grep -vq ':1$' && { say "refused: the main run's family weights are not all 1: $OFW"; exit 5; }
NF=$(echo "$OFW" | tr , '\n' | grep -c .)
FAM_W=${FAM_W:-$(echo "$OFW" | sed "s/:1/:$BASE_W/g"),ext_app_ours:$APP_W,ext_app_nist:$APP_W,ext_rs_slopes:$RS_W,ext_rs_wedges:$RS_W}
TOT=$((NF * BASE_W + 2 * APP_W + 2 * RS_W))
SHARE=$(awk -v t=$TOT -v a=$APP_W 'BEGIN{printf "%.1f", 100 * 2 * a / t}'); RSHARE=$(awk -v t=$TOT -v a=$RS_W 'BEGIN{printf "%.1f", 100 * 2 * a / t}')
if [ "$DRY" = 1 ]; then
  say "DRY: all checks passed; would start $N from $SRC/latest.pt (iteration $IT; trainer stopped: $STOPPED), $ENVS envs, END $END, flags $(basename $FL) + family weights, realism override '${OVR}'"
  say "DRY code: tree $TH -> $NTH, acp/ $AH -> $NAH (identical), files differing: $CDIFF"
  say "DRY data: $DATA, differs from $ODATA only in: ${CD#OK }"
  say "DRY families: $NF at $BASE_W + ext_app_ours / ext_app_nist at $APP_W ($SHARE % of goal envs) + ext_rs_slopes / ext_rs_wedges at $RS_W ($RSHARE %), $TOT pattern turns: $FAM_W"
  say "DRY label cache: $LAB $([ -f $LAB ] && echo present || echo MISSING)"
  say "DRY train args: $TA"; exit 0
fi
[ -f $LAB ] || { say "refused: label cache $LAB missing (run the preflight)"; rmdir $N/probe $N 2>/dev/null; exit 7; }
mkdir -p $N/cfg; cp $CFGSRC $N/cfg/$DATA; cp $LAB $N/cfg/labels_$DATA.pt
cp -a $SRC/pool_archive $N/pool_archive 2>/dev/null || mkdir -p $N/pool_archive
for f in approach_state.json zone_state.json START_IT; do [ -f $SRC/$f ] && cp $SRC/$f $N/; done
cp $SRC/latest.pt $N/latest.pt; cp $SRC/latest.pt $N/ckpt_start_from_T_anchor_$IT.pt; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -d" " -f1 $N/START_SHA)" = "$(sha256sum $SRC/latest.pt | cut -d" " -f1)" ] || { say "checkpoint copy differs; aborted"; exit 6; }
{ echo "# $NAME flags $(date -u +%FT%TZ): $(basename $FL) of the main run, unchanged, + ONE block at the end: family weights, own walk log / probes (later lines win)"; cat $FL; echo
  echo "# $NAME block (user 2026-12-04 \"do those three as you recommend\"): $NF families at $BASE_W, ext_app_ours / ext_app_nist at $APP_W = $SHARE % of goal envs, ext_rs_slopes / ext_rs_wedges at $RS_W = $RSHARE %"
  echo "ACP_GOAL_FAM_W=$FAM_W"
  echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; } > $N/flags_$SES.env
printf '%s\n' "$TA" > $N/train_args.txt
cat > $N/run.sh <<RUN
#!/bin/bash
# $NAME: continuation of $(basename $SRC) from iteration $IT with the apparatus tiles and ramp-stand routes added (launch_M_main_1gpu.sh, $(date -u +%FT%TZ)).
# One start, no auto-restart (like the main run's run.sh); a second start resumes from latest.pt.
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
  \$PY -m acp.realism_gate --data \$T/cfg/$DATA --run \$T >> \$T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch \$T/FAILED; exit 3; }
  log "realism gate ok; train -> $END (flags \$(basename \$FLAGS))"
  \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
sed -e "s#$(basename $SRC)#$NAME#g" $SRC/export_watch.sh > $N/export_watch.sh
cp $SRC/gait100_watch.py $SRC/gs100_watch.py $N/ 2>/dev/null
cp $0 $N/launch_M_main_1gpu.sh
tmux new-session -d -s ${SES}_train "HOME=$HOME bash $N/run.sh"
sleep 5
tmux new-session -d -s ${SES}_export "HOME=$HOME bash $N/export_watch.sh"
[ -f $N/gait100_watch.py ] && tmux new-session -d -s ${SES}_gait100 "python3 $N/gait100_watch.py $N $B/runs/gaitall_tg_1gpu"
[ -f $N/gs100_watch.py ] && tmux new-session -d -s ${SES}_gs100 "python3 $N/gs100_watch.py $N $((IT / 100 * 100))"
say "START $NAME: resumed from $(basename $SRC) latest.pt (iteration $IT), 1 GPU, $ENVS envs, END $END; code $TH -> $NTH (only tools/audit_objects.py; acp/ $AH unchanged); data $DATA (apparatus tiles + ramp-stand routes, wall_slots 768; was $ODATA); families $NF at $BASE_W + ext_app_* at $APP_W = $SHARE % + ext_rs_* at $RS_W = $RSHARE % of goal envs; flags flags_$SES.env; tmux ${SES}_train / _export / _gait100 / _gs100."
