#!/bin/bash
# M_main_1gpu restart on the v3 training data (user, 2026-12-05 ~12:15 am PT: "once both are done, you can restart the main run with the
# updated maps"). Prepared by the eval monitor 2026-12-05; NOT launched by it. Structure of continue_v2.sh: same run folder, same recipe;
# --data -> the staged v3 cfg (VER=v3b default: exact handrail / bar cylinders on the captured-stairs tiles; VER=v3 the square-bar build),
# --iters END (default 39000), resume from latest.pt (37,000), flags = flags_M_main.env with one more line: ACP_GOAL_FAM_W = its current
# (last) value + ext_captured_stairs:2 (all other weights unchanged). The run's code is unchanged (the cylinder fix is in the data).
# Refuses unless: no GPU process (compute or graphics), no acp.train process, the student marker exists, every staged file has its hash,
# latest.pt is iteration 37,000. HOME for the run = RUNHOME (default: $HOME if it has acp_env, else /var/tmp/acp2home).
# Then tmux M_main_train4 runs run_v3.sh: the realism gate on the run's cfg copy, then acp.train (progress.log, train.out, gate.log as before).
# 2026-12-05 v3c (eval monitor): v3b died at load (acp/data.py _goals, 12 ext_slopes pieces with an empty route); v3c = v3b minus those
# 12 pieces, same rasters (scan = v3b scan); default VER is now v3c. Before writing, the v3b attempt's run files are kept as *.v3b_attempt.
# DRY=1: checks + the files it would write (to /tmp) + the train args / flags / run.sh diffs; launches nothing, writes nothing in the run.
set -u
B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/M_main_1gpu; END=${END:-39000}; DRY=${DRY:-0}; VER=${VER:-v3c}
STUDENT=$B/students/STUDENT_DONE
log(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" = 1 ] || echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
refuse(){ log "restart_v3 refused: $*"; [ "$DRY" = 1 ] || exit 7; RC=7; }
RC=0
case $VER in
  v3c) CFG=ft_s3_df_v5zb_app_rs_v3c.json; GOAL=goal_tiles_v5zb_app_rs_v3c.json; SCAN=hmap_ext_v5zb_app_v3b_40mm.npz
       H_CFG=8316b90ae8699491; H_GOAL=05467823688dcdab; H_SCAN=0b649727424109b2; H_STAMP=82a56eeaae06718b; H_OBJ=489810a4892099bd ;;
  v3b) CFG=ft_s3_df_v5zb_app_rs_v3b.json; GOAL=goal_tiles_v5zb_app_rs_v3b.json; SCAN=hmap_ext_v5zb_app_v3b_40mm.npz
       H_CFG=1a661fe8b43c3b66; H_GOAL=939b47f95a36d67c; H_SCAN=0b649727424109b2; H_STAMP=41d740940126fbc7; H_OBJ=f50e189226923793 ;;
  v3)  CFG=ft_s3_df_v5zb_app_rs_v3.json; GOAL=goal_tiles_v5zb_app_rs_v3.json; SCAN=hmap_ext_v5zb_app_v3_40mm.npz
       H_CFG=4843287111ddbc4c; H_GOAL=1f3c100a9942b28d; H_SCAN=e357dfe1cea91360; H_STAMP=f865b3bf92214004; H_OBJ=f50e189226923793 ;;
  *) echo "VER must be v3c, v3b or v3"; exit 9 ;;
esac
PHYS=hmap_ext_v5zb_app_v3_phys_40mm.npz; H_PHYS=91e3721b59b07182
chk(){ sha256sum "$1" 2>/dev/null | grep -q "^$2" || refuse "$(basename $1) sha256 != $2*"; }
# 0. the run's python: run.sh uses $HOME/acp_env; on acp2 the login home is read-only and the venv is /var/tmp/acp2home/acp_env
RUNHOME=${RUNHOME:-$HOME}; [ -x $RUNHOME/acp_env/bin/python ] || RUNHOME=/var/tmp/acp2home
[ -x $RUNHOME/acp_env/bin/python ] || refuse "no acp_env python under \$HOME or /var/tmp/acp2home"
PY=$RUNHOME/acp_env/bin/python
# 1. nothing running on the GPU (compute apps AND graphics apps: the student's EGL collectors show as type G only), no trainer, the student done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || refuse "a GPU compute app is running"
nvidia-smi 2>/dev/null | grep -E "^\|\s+[0-9]+\s+\S+\s+\S+\s+[0-9]+\s+(C|G|C\+G)\s" | grep -q python && refuse "a python process holds the GPU (nvidia-smi process table)"
ps -eo cmd | grep -E "python -m [a]cp\.train" | grep -q . && refuse "an acp.train process is running"
[ -f $STUDENT ] || refuse "student marker $STUDENT missing"
# 2. staged files and hashes
chk $B/data/cfg/$CFG $H_CFG; chk $B/data/goals/$GOAL $H_GOAL; chk $B/data/clips/$SCAN $H_SCAN; chk $B/data/clips/$PHYS $H_PHYS
chk $B/data/goals/$GOAL.app_solid_audit.json $H_STAMP; chk $B/data/goals/$GOAL.objaudit_s3_ws768_${H_GOAL}.json $H_OBJ
python3 -c "import json,sys; c=json.load(open('$B/data/cfg/$CFG')); sys.exit(0 if (c['hmap'],c['hmap_phys'],c['goal_tiles']['file'])==('$SCAN','$PHYS','$B/data/goals/$GOAL') else 1)" \
  || refuse "cfg $CFG does not name $SCAN / $PHYS / $GOAL"
# 3. resume point: latest.pt is iteration 37,000 (same content as ckpt_037000.pt; the two files differ in bytes, checked 2026-12-05)
IT=$(CUDA_VISIBLE_DEVICES= timeout 300 nice -n 10 $PY -c "import torch; print(int(torch.load('$T/latest.pt', map_location='cpu', weights_only=False)['it']))" 2>/dev/null)
[ "$IT" = "${EXPECT_IT:-37000}" ] || refuse "latest.pt iteration '$IT' != ${EXPECT_IT:-37000}"
[ -f $T/.started ] || refuse "$T/.started missing (run.sh would check START_SHA against latest.pt)"
# 4. files: cfg copy, labels, flags, train args, run script (DRY: under /tmp)
if [ "$DRY" != 1 ]; then for f_ in flags_M_main_v3.env train_args_v3.txt run_v3.sh; do [ -f $T/$f_ ] && [ ! -e $T/$f_.v3b_attempt ] && cp -p $T/$f_ $T/$f_.v3b_attempt; done; fi
W=$T; [ "$DRY" = 1 ] && { W=$(mktemp -d /tmp/restart_v3_dry.XXXX); mkdir -p $W/cfg; }
[ -e $W/cfg/$CFG ] || cp $B/data/cfg/$CFG $W/cfg/$CFG
[ -f $T/cfg/labels_$CFG.pt ] || cp $T/cfg/labels_ft_s3_df_v5zb_app_rs.json.pt $W/cfg/labels_$CFG.pt      # same reference sets, only tiles differ
FW_OLD=$(set -a; . <(grep -v '^#' $T/flags_M_main.env); echo "$ACP_GOAL_FAM_W")
case ",$FW_OLD," in *,ext_captured_stairs:*) refuse "flags already weight ext_captured_stairs" ;; esac
FW_NEW="$FW_OLD,ext_captured_stairs:2"
{ cat $T/flags_M_main.env
  echo ""
  echo "# restart_v3.sh ($VER, $(date -u +%F)): v3 data (captured garage / home stairs, nosed supports, station fix); ACP_GOAL_FAM_W = the line"
  echo "# above + ext_captured_stairs:2 (user 2026-12-04 8-9 pm PT: family weight 2); every other weight unchanged"
  echo "ACP_GOAL_FAM_W=$FW_NEW"; } > $W/flags_M_main_v3.env
sed -e "s#--data [^ ]*#--data $T/cfg/$CFG#" -e "s#--iters [0-9]*#--iters $END#" $T/train_args.txt > $W/train_args_v3.txt
grep -q -- "--resume" $W/train_args_v3.txt || refuse "train args lack --resume"
sed -e "s#cfg/ft_s3_df_v5zb_app_rs_v2.json#cfg/$CFG#" -e "s#train -> 38000 (v2 tiles)#train -> $END ($VER tiles)#" -e "s#train_args_v2b.txt#train_args_v3.txt#" \
    -e "s#FLAGS=\${FLAGS:-\$T/flags_M_main.env}#FLAGS=\${FLAGS:-\$T/flags_M_main_v3.env}#" \
    -e "s#^\# run_v2b.sh (2026-12-04): run.sh with the v2 cfg and --iters 38000.#\# run_v3.sh (restart_v3.sh, $VER): run_v2b.sh with the $VER cfg, flags_M_main_v3.env and --iters $END.#" \
    $T/run_v2b.sh > $W/run_v3.sh
grep -q "cfg/$CFG" $W/run_v3.sh && grep -q flags_M_main_v3.env $W/run_v3.sh && grep -q train_args_v3.txt $W/run_v3.sh || refuse "run_v3.sh not patched"
echo "--- python $PY (HOME for the run $RUNHOME); latest.pt iteration $IT"
echo "--- VER $VER  cfg $CFG  goal $GOAL  scan $SCAN  phys $PHYS  END $END"
echo "--- train_args diff (train_args.txt -> train_args_v3.txt):"; diff <(tr " " "\n" < $T/train_args.txt) <(tr " " "\n" < $W/train_args_v3.txt)
echo "--- flags diff (flags_M_main.env -> flags_M_main_v3.env):"; diff $T/flags_M_main.env $W/flags_M_main_v3.env
echo "--- effective ACP_GOAL_FAM_W: $(set -a; . <(grep -v '^#' $W/flags_M_main_v3.env); echo "$ACP_GOAL_FAM_W")"
echo "--- run.sh diff (run_v2b.sh -> run_v3.sh):"; diff $T/run_v2b.sh $W/run_v3.sh
if [ "$DRY" = 1 ]; then echo "--- DRY: checks rc $RC (0 = all passed); files in $W; nothing launched"; exit $RC; fi
log "restart_v3 ($VER): resuming from latest.pt (ckpt_037000) to $END on $CFG, flags_M_main_v3.env (+ ext_captured_stairs:2); tmux M_main_train4"
tmux kill-session -t M_main_train3 2>/dev/null
tmux new-session -d -s M_main_train4 "HOME=$RUNHOME bash $T/run_v3.sh"
