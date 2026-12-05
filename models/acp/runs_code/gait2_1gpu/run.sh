#!/bin/bash
# fix31_1gpu (2026-12-02; user: "restart from the 31,000 baseline with the fixes"). Copy of smpf_1gpu/run.sh with: run dir fix31_1gpu, ONE code
# folder fix31_1gpu/code (= smpf_1gpu/code + ontop + stairland + fix31 patches, all behind default-off flags), flags FLAGS (default
# flags_fix31.env), start = latest.pt = verified copy of backups/s3_ft1_20261201/ckpt/ckpt_031000.pt (sha256 checked here).
# 12,000 envs, 2 x 4x4 + 5 stair goal families, data cfg/ft_s3_df_v5z_nh.json (v5z minus the harvest sets; gait2), planner archive empty. Usage: bash run.sh  (launch.sh starts it)
set -u
B=/mnt/filesystem-g4/tracks/acp; R=$B/runs; T=$R/gait2_1gpu; FT=$R/finetune_ft1; CODE=$T/code
PY=$HOME/acp_env/bin/python; END=${FIX_END:-36000}; FLAGS=${FLAGS:-$T/flags_gait2.env}
BK=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; WANT=d43e079a0fcaed571cfa7811f2cfacafcbe2fc437e0b444629afa6347bf2bd30
log() { echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
mkdir -p $T/pool_archive
if [ ! -f $T/latest.pt ]; then cp $BK $T/latest.pt; log "copied backup ckpt_031000 -> latest.pt"; fi
if [ ! -f $T/.started ]; then                       # first start: the start checkpoint must be 31,000 exactly
  GOT=$(sha256sum $T/latest.pt | cut -d" " -f1)
  [ "$GOT" = "$WANT" ] || { log "latest.pt sha256 $GOT != ckpt_031000 $WANT: refused"; touch $T/FAILED; exit 4; }
  [ -f $T/approach_state.json ] || cp $R/s3_ft1/approach_state.json $T/
  date -u +%FT%TZ > $T/.started
fi
rm -f $T/DONE $T/FAILED
( set -a; . <(grep -v '^#' $FLAGS); set +a
  env | grep -E "^ACP_|^X2_" | sort > $T/flags_used.txt; echo "$FLAGS" > $T/flags_file_used.txt
  cd $CODE
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then log "GPU busy: refused"; touch $T/FAILED; exit 2; fi
  $PY -m acp.realism_gate --data $T/cfg/ft_s3_df_v5z_nh.json --run $T >> $T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch $T/FAILED; exit 3; }
  log "realism gate ok; train -> $END (flags $(basename $FLAGS))"
  $PY -m acp.train --data $T/cfg/ft_s3_df_v5z_nh.json --run $T --envs 12000 --iters $END --njmax 450 --resume --stage 3 --init $FT/init_ckpt_023000.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $T/hb.json >> $T/train.out 2>&1
  rc=$?; log "train exit $rc"; [ $rc = 0 ] && touch $T/DONE || touch $T/FAILED )
