#!/usr/bin/env bash
# Desktop CPU smoke of the fresh-run chain (LAUNCH agent, 2026-11-30): stage 1 from RANDOM weights with 2 data-parallel ranks (gloo,
# CPU, MuJoCo Warp on the CPU), stage 2 from its checkpoint, pair export with the run's flags (ACP_FLAGS_FILE), deploy compat test.
# No GPU (CUDA hidden), nice 19, one memory cap. Not a training run: a few iterations on a few envs.
#   bash cpu_smoke.sh <out dir> <stage-1 data cfg (local paths)> [<stage-3 data cfg>]      -> <out>/DONE or <out>/FAILED, log <out>/smoke.log
set -u
O=$1; CFG=$2; HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); SRC=$(cd "$HERE/../.." && pwd); W=$(cd "$SRC/../../.." && pwd)
PY=${PY:-$HOME/acp_local/env/bin/python}; TR=$(dirname "$PY")/torchrun; NE=${NE:-32}; export PY TR CFG
mkdir -p "$O"; rm -f "$O/DONE" "$O/FAILED"; L=$O/smoke.log; : > "$L"
say() { echo "$(date +%FT%T) $*" >> "$L"; }
fail() { say "FAILED: $*"; echo "$*" > "$O/FAILED"; exit 1; }
FL=$O/flags.env; cp "$HERE/../../ops/nebius_flags.env" "$FL"; echo "ACP_SET_W_MULT=" >> "$FL"   # same rule as fresh_run.sh
set -a; . <(grep -v "^#" "$FL"); set +a
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 ACP_TOOLS_DIR=$HOME/acp_local/tools ACP_ARM_DATA=${ACP_ARM_DATA:-$HOME/harvested-motions/data/release_extras}
REPO_SRC=$SRC; SRC=$O/code; rsync -a --delete --exclude=gear_sonic/data --exclude=__pycache__ --exclude=scratch --exclude=staged --exclude=data_build "$REPO_SRC/" "$SRC/"
rsync -a --exclude=__pycache__ "$W/config/" "$SRC/config/"   # sim realism config, found above acp/ (as code_frozen/config on the node)
[ -e "$SRC/gear_sonic/data" ] || ln -s "${GS_DATA:-$HOME/acp_local/code_test/gear_sonic/data}" "$SRC/gear_sonic/data"   # robot assets (not in the repo)
[ -e "$SRC/tools/simcheck" ] || ln -s "$HOME/acp_local/tools/simcheck" "$SRC/tools/simcheck"   # desktop copy of the simcheck package
export ACP_TOOLS_DIR=$SRC/tools ACP_DIST_BACKEND=gloo ACP_SMOKE_PREFILL=2000 PYTHONPATH=$SRC
cd "$SRC"
rank() {  # $1 run dir, rest: train args (2 ranks, CPU)
  local R=$1; shift
  ACP_TRAIN_ARGS="--data $CFG --run $R --device cpu --njmax 450 --heartbeat $R/hb.json --ckpt-every 1 --resume $*" \
  ACP_RANK_LOG_DIR=$R nice -n 19 "$TR" --standalone --nproc_per_node 2 --no-python bash -c \
    'export ACP_DIST=1; if [ "$RANK" -gt 0 ]; then exec "$0" -m acp.train $ACP_TRAIN_ARGS >> "$ACP_RANK_LOG_DIR/rank$RANK.out" 2>&1; fi; exec "$0" -m acp.train $ACP_TRAIN_ARGS' "$PY"
}
say "stage 1 from random weights, 2 ranks x $((NE / 2)) envs"
R1=$O/s1; mkdir -p "$R1"
timeout 5400 bash -c "$(declare -f rank); rank $R1 --stage 1 --envs $NE --iters 2" >> "$R1/train.out" 2>&1 || fail "stage 1 (see $R1/train.out)"
[ -f "$R1/ckpt_000002.pt" ] || fail "stage 1 wrote no ckpt_000002.pt"
grep -m1 "\[env\] envs" "$R1/train.out" >> "$L"
say "stage 2 from the stage-1 checkpoint (planner from scratch)"
R2=$O/s2; mkdir -p "$R2"
timeout 5400 bash -c "$(declare -f rank); rank $R2 --stage 2 --init $R1/ckpt_000002.pt --envs $NE --iters 4 --planner-arch attn --u-obs 1 --u-rew 2 --n-ann 4 --rec-envs $NE --replay 100000 --probe-envs 4 --gate-signal probe --ramp-gate 0" >> "$R2/train.out" 2>&1 || fail "stage 2 (see $R2/train.out)"
[ -f "$R2/ckpt_000004.pt" ] || fail "stage 2 wrote no ckpt_000004.pt"
CK=$R2/ckpt_000004.pt; PI=000004
if [ -n "${3:-}" ]; then   # optional stage 3 (goal tiles cfg), with the stage-3 launcher args of fresh_run.sh at smoke size
  say "stage 3 from the stage-2 checkpoint"
  R3=$O/s3_smk; mkdir -p "$R3"
  CFG=$3 timeout 7200 bash -c "$(declare -f rank); rank $R3 --stage 3 --init $R2/ckpt_000004.pt --envs $NE --iters 6 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 4 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 1 --replay 100000 --rec-envs $NE --probe-envs 4 --gate-signal probe --ramp-gate 0" >> "$R3/train.out" 2>&1 || fail "stage 3 (see $R3/train.out)"
  [ -f "$R3/ckpt_000006.pt" ] || fail "stage 3 wrote no ckpt_000006.pt"
  grep -m6 "^\[pool\]\|^\[pad\]\|^\[stage 3\]" "$R3/train.out" >> "$L"
  CK=$R3/ckpt_000006.pt; PI=000006
fi
say "export (desk_export.sh with ACP_FLAGS_FILE) and deploy compat"
D=$O/pair_$PI; mkdir -p "$D"; cp "$CK" "$D/tracker_ckpt_$PI.pt"
ACP_FLAGS_FILE=$FL timeout 3600 bash "$REPO_SRC/ops/desk_export.sh" "$D" "$SRC" >> "$L" 2>&1 || fail "export (see $D/*.out)"
${SYS_PY:-$HOME/miniconda3/bin/python3} "$REPO_SRC/ops_g8/fresh/test_deploy_compat.py" "$D" --flags "$FL" >> "$L" 2>&1 || fail "deploy compat"
say "PASS"; touch "$O/DONE"
