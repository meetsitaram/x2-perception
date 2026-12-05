#!/bin/bash
# gaitall_tg_1gpu (2026-12-03, user: "Stalling bugs needs to be fixed to see further progress"): run C (gaitall_1gpu) continued from its
# newest checkpoint with the turn-station gate (ACP_TURN_GATE=1, acp/turn_gate.py). Generated from C run.sh: run dir gaitall_tg_1gpu, code =
# C code + build/patch_turn_gate.py + acp/turn_gate*.py, flags FLAGS (default flags_gaitall_tg.env = C flags + the gate block), start =
# latest.pt = copy of C newest checkpoint (sha256 in START_SHA, checked on the first start). Train command line identical to C.
set -u
B=/mnt/filesystem-g4/tracks/acp; R=$B/runs; T=$R/gaitall_tg_1gpu; FT=$R/finetune_ft1; CODE=$T/code
PY=$HOME/acp_env/bin/python; END=${FIX_END:-36000}; FLAGS=${FLAGS:-$T/flags_gaitall_tg.env}
log() { echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
mkdir -p $T/pool_archive
if [ ! -f $T/.started ]; then                       # first start: latest.pt must be the recorded copy of C checkpoint
  GOT=$(sha256sum $T/latest.pt | cut -d" " -f1); WANT=$(cut -d" " -f1 $T/START_SHA)
  [ "$GOT" = "$WANT" ] || { log "latest.pt sha256 $GOT != START_SHA $WANT: refused"; touch $T/FAILED; exit 4; }
  date -u +%FT%TZ > $T/.started
fi
rm -f $T/DONE $T/FAILED
( set -a; . <(grep -v '^#' $FLAGS); set +a
  env | grep -E "^ACP_|^X2_" | sort > $T/flags_used.txt; echo "$FLAGS" > $T/flags_file_used.txt
  cd $CODE
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then log "GPU busy: refused"; touch $T/FAILED; exit 2; fi
  $PY -m acp.realism_gate --data $T/cfg/ft_s3_df_v5zb_nh_ns.json --run $T >> $T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch $T/FAILED; exit 3; }
  log "realism gate ok; train -> $END (flags $(basename $FLAGS))"
  $PY -m acp.train --data $T/cfg/ft_s3_df_v5zb_nh_ns.json --run $T --envs 12000 --iters $END --njmax 450 --resume --stage 3 --init $FT/init_ckpt_023000.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $T/hb.json >> $T/train.out 2>&1
  rc=$?; log "train exit $rc"; [ $rc = 0 ] && touch $T/DONE || touch $T/FAILED )
