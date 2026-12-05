#!/usr/bin/env bash
# Desktop CPU smoke of the FINE-TUNE path (fresh_run.sh MODE=finetune): 2 gloo ranks on the CPU, stage 3 from the release checkpoint
# 23,000 on the finetune v5u cfg (make_cfgs.py --finetune, local paths) with ops/nebius_flags.env + the ACP_FT_* settings (ramp
# shortened to 2 iterations), a few iterations on a few envs; then pair export with the run's flags and the deploy compat test.
# Not a training run. Run it under a memory cap (desktop rule): systemd-run --user --scope -p MemoryMax=40G bash ft_cpu_smoke.sh ...
#   bash ft_cpu_smoke.sh <out dir> <release ckpt_023000.pt> <ft_s3_v5u.json (local paths)>   -> <out>/DONE or <out>/FAILED, <out>/smoke.log
set -u
O=$1; CK0=$2; CFG=$3; HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); SRC=$(cd "$HERE/../.." && pwd); W=$(cd "$SRC/../../.." && pwd)
PY=${PY:-$HOME/acp_local/env/bin/python}; TR=$(dirname "$PY")/torchrun; NE=${NE:-32}; NIT=${NIT:-3}; export PY TR CFG
mkdir -p "$O"; rm -f "$O/DONE" "$O/FAILED"; L=$O/smoke.log; : > "$L"
say() { echo "$(date +%FT%T) $*" >> "$L"; }
fail() { say "FAILED: $*"; echo "$*" > "$O/FAILED"; exit 1; }
FL=$O/flags.env
{ cat "$HERE/../../ops/nebius_flags.env"; echo "ACP_SET_W_MULT="
  echo "ACP_FT_KL=0.004 ACP_FT_CLIP=0.1 ACP_FT_ENT=0.001 ACP_FT_LR_MAX=1.25e-5 ACP_FT_STD_CAP=1 ACP_FT_PLR0=2.5e-5"
  echo "ACP_FT_RAMP=2 ACP_FT_IT0=23000 ACP_FT_ANCHOR_W=0.1 ACP_FT_ANCHOR_CKPT=$CK0"; } > "$FL"
set -a; . <(grep -v "^#" "$FL"); set +a
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 ACP_ARM_DATA=${ACP_ARM_DATA:-$HOME/harvested-motions/data/release_extras}
REPO_SRC=$SRC; SRC=$O/code; rsync -a --delete --exclude=gear_sonic/data --exclude=__pycache__ --exclude=scratch --exclude=staged --exclude=data_build "$REPO_SRC/" "$SRC/"
rsync -a --exclude=__pycache__ "$W/config/" "$SRC/config/"
[ -e "$SRC/gear_sonic/data" ] || ln -s "${GS_DATA:-$HOME/acp_local/code_test/gear_sonic/data}" "$SRC/gear_sonic/data"
[ -e "$SRC/tools/simcheck" ] || ln -s "$HOME/acp_local/tools/simcheck" "$SRC/tools/simcheck"
export ACP_TOOLS_DIR=$SRC/tools ACP_DIST_BACKEND=gloo ACP_SMOKE_PREFILL=2000 PYTHONPATH=$SRC
cd "$SRC"
say "ft_test"; "$PY" -m acp.ft_test >> "$L" 2>&1 || fail "acp.ft_test"
say "realism gate on $CFG"; "$PY" -m acp.realism_gate --data "$CFG" --run "$O" >> "$L" 2>&1 || fail "realism gate refused $CFG"
R=$O/s3_ft; mkdir -p "$R"; END=$((23000 + NIT))
say "stage 3 fine-tune from $CK0, 2 ranks x $((NE / 2)) envs, to $END"
ACP_TRAIN_ARGS="--data $CFG --run $R --device cpu --njmax 450 --heartbeat $R/hb.json --ckpt-every 1 --resume --stage 3 --init $CK0 --envs $NE --iters $END --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 100000 --rec-envs $NE --probe-envs 4 --gate-signal probe --ramp-gate 0" \
ACP_RANK_LOG_DIR=$R timeout 7200 nice -n 19 "$TR" --standalone --nproc_per_node 2 --no-python bash -c \
  'export ACP_DIST=1; if [ "$RANK" -gt 0 ]; then exec "$0" -m acp.train $ACP_TRAIN_ARGS >> "$ACP_RANK_LOG_DIR/rank$RANK.out" 2>&1; fi; exec "$0" -m acp.train $ACP_TRAIN_ARGS' "$PY" >> "$R/train.out" 2>&1 \
  || fail "stage 3 (see $R/train.out)"
[ -f "$R/ckpt_$(printf %06d $END).pt" ] || fail "no ckpt_$(printf %06d $END).pt"
grep -m12 "^\[ft\]\|^\[resume\]\|^\[pool\]\|^\[pad\]\|^\[stage 3\]" "$R/train.out" >> "$L"
ENVS=$NE python3 "$HERE/ft_smoke_check.py" "$R" >> "$L" 2>&1
say "export (desk_export.sh with ACP_FLAGS_FILE) and deploy compat"
D=$O/pair_$END; mkdir -p "$D"; cp "$R/ckpt_$(printf %06d $END).pt" "$D/tracker_ckpt_$END.pt"
ACP_FLAGS_FILE=$FL timeout 3600 bash "$REPO_SRC/ops/desk_export.sh" "$D" "$SRC" >> "$L" 2>&1 || fail "export (see $D/*.out)"
${SYS_PY:-$HOME/miniconda3/bin/python3} "$REPO_SRC/ops_g8/fresh/test_deploy_compat.py" "$D" --flags "$FL" >> "$L" 2>&1 || fail "deploy compat"
say "PASS"; touch "$O/DONE"
