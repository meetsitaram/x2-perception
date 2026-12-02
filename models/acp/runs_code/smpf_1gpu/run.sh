#!/bin/bash
# smpf_1gpu (2026-12-02): copy of pqv3_1gpu/run.sh; run dir smpf_1gpu, code $T/code, flags flags_smpf.env (PLAN_STEP_MARKED_PLANNER_FEEDBACK Parts A+B)
# pqv3 single-GPU stage-3 fine-tune (user 2026-12-01: "i have the single gpu node. build, test, prepare and run on that node for now").
# From s3_ft1 ckpt_031000, 12,000 envs, 4x4 + stair goal families only, planner archive EMPTY, code frozen in $T/code_snapshot.
# Flags: flags_smpf.env (= finetune_ft1/flags_pqv2.env + pqv3 lines at the end). Run to PQ_END (33,000). Usage: bash run.sh
set -u
B=/mnt/filesystem-g4/tracks/acp/runs; T=$B/smpf_1gpu; FT=$B/finetune_ft1; CODE=$T/code
PY=$HOME/acp_env/bin/python; END=${PQ_END:-36000}; CK=$B/s3_ft1/ckpt_031000.pt
log() { echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
mkdir -p $T/pool_archive
[ -f $T/latest.pt ] || { cp $CK $T/latest.pt; cp $B/s3_ft1/approach_state.json $T/ 2>/dev/null; log "copied ckpt_031000 -> latest.pt (+approach_state.json); archive empty"; }
rm -f $T/DONE $T/FAILED
( set -a; . <(grep -v '^#' $T/flags_smpf.env); set +a
  env | grep -E "^ACP_|^X2_" | sort > $T/flags_used.txt
  cd $CODE
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then log "GPU busy: refused"; touch $T/FAILED; exit 2; fi
  $PY -m acp.realism_gate --data $FT/cfg/ft_s3_df.json --run $T >> $T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch $T/FAILED; exit 3; }
  log "realism gate ok; train -> $END"
  $PY -m acp.train --data $FT/cfg/ft_s3_df.json --run $T --envs 12000 --iters $END --njmax 450 --resume --stage 3 --init $FT/init_ckpt_023000.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $T/hb.json >> $T/train.out 2>&1
  rc=$?; log "train exit $rc"; [ $rc = 0 ] && touch $T/DONE || touch $T/FAILED )
