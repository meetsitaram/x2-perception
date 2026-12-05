#!/usr/bin/env bash
# One ACP run on one GPU of the 8-GPU node (2026-11-30; user: "you have all the gpus - use them however they helps us"; one job per GPU;
# "make sure the cpu/memory contention doesn't happen across different runs"). Run as ubuntu (sudo); every job runs as uid 1001.
#   GPU=<k> RUN_NAME=<name> [FAMW=...] [PROFILE_ENV="..."] [ZCTRL="..."] [SEED=0] [LABEL=...] bash .../ops/run_g8.sh <FROM_CKPT> [ITERS_MORE=3000]
# Trainer: systemd service acp-<name> (cgroup: AllowedCPUs = 16 logical CPUs on the GPU's own socket, MemoryMax 160G), numactl bound
# to that NUMA node, CUDA_VISIBLE_DEVICES=k, OMP/MKL/OPENBLAS 8 threads. Export loop and stage watcher: services in acp-aux.slice
# (CPUs 64-95 and 160-191, nice 19, the slice capped at 300G).
set -u
T=/mnt/filesystem-g4/tracks/acp; U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
PY=/opt/acp_home/acp_env/bin/python; RUNN=${RUN_NAME:?}; RUN=$T/runs/$RUNN; FROM=${1:?checkpoint}; MORE=${2:-3000}; G=${GPU:?}
CPUS=(0-15 16-31 32-47 48-63 96-111 112-127 128-143 144-159); NODE=$(( G < 4 ? 0 : 1 ))
systemctl is-active --quiet acp-$RUNN && { echo "service acp-$RUNN is running"; exit 1; }
nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU $G busy"; exit 1; }
$U mkdir -p $RUN
[ -f $RUN/latest.pt ] || { $U cp -p "$FROM" $RUN/forked_from_$(basename "$FROM"); $U cp -p "$FROM" $RUN/latest.pt; }
if [ ! -d $RUN/code_frozen ]; then
  SRC=${CODE_FROM:-$T/code}
  $U rsync -a --exclude='gear_sonic/data' --exclude='cfg' --exclude='__pycache__' --exclude='scratch' --exclude='*.pt' --exclude='data_build' --exclude='staged' "$SRC/" $RUN/code_frozen/
  [ -e $RUN/code_frozen/gear_sonic/data ] || $U ln -s $T/code/gear_sonic/data $RUN/code_frozen/gear_sonic/data
  [ -e $RUN/code_frozen/cfg ] || $U ln -s $T/code/cfg $RUN/code_frozen/cfg
  $U bash -c "cd $RUN/code_frozen && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > $RUN/code_hash.txt && echo \"combined \$(cut -d' ' -f1 $RUN/code_hash.txt | sha256sum | cut -c1-16)  source $SRC  \$(cat $T/ops_g8/REPO_STATE.txt 2>/dev/null)\" >> $RUN/code_hash.txt"
fi
[ -n "${ZCTRL:-}" ] && [ ! -f $RUN/zone_ctrl.txt ] && echo "$ZCTRL" | $U tee $RUN/zone_ctrl.txt > /dev/null
DCFG=${DATA_CFG:-$T/data/cfg/stage3v5_sets.json}      # 2026-11-30: v5s = 4x4 tiles re-stamped as solid boxes
printf 'FAMW=%q\nPROFILE_ENV=%q\nSEED=%q\nGPU=%q\nDATA_CFG=%q\n' "${FAMW:-}" "${PROFILE_ENV:-}" "${SEED:-0}" "$G" "$DCFG" | $U tee $RUN/profile.env > /dev/null
IT0=$($U CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$(ls $RUN/forked_from_*.pt | head -1)" | tail -1)
ITERS=$((IT0 + MORE))
ENVV="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 ACP_GOAL_TURN_REPEAT=4 ACP_SET_W_MULT=pico1128:3,turn_place:3 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto ACP_ZONE=1 ${FAMW:+ACP_GOAL_FAM_W=$FAMW} ${PROFILE_ENV:-}"
EX="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed ${SEED:-0} --init $RUN/latest.pt"
printf '%s DATA=%s\nEXTRA=%s\nnode acp8 GPU %s (CPUs %s, NUMA %s); from %s, iteration %s to %s (36,000 envs); started %s; %s\n' "$ENVV" "$T/data/cfg/stage3v5_sets.json" "$EX" "$G" "${CPUS[$G]}" "$NODE" "$FROM" "$IT0" "$ITERS" "$(date -u +%FT%TZ)" "${LABEL:-} data $(basename $DCFG)" | $U tee -a $RUN/launch_flags.txt > /dev/null
SE=""; for kv in $ENVV; do SE="$SE -E $kv"; done
sudo systemd-run --unit acp-$RUNN --collect -p AllowedCPUs=${CPUS[$G]} -p MemoryMax=160G -p WorkingDirectory=/tmp \
  -E HOME=/opt/acp_home -E PATH=/usr/local/bin:/usr/bin:/bin -E CUDA_VISIBLE_DEVICES=$G -E CPU_SET=${CPUS[$G]} -E NUMA_NODE=$NODE \
  -E OMP_NUM_THREADS=8 -E MKL_NUM_THREADS=8 -E OPENBLAS_NUM_THREADS=8 -E DATA=$DCFG -E "EXTRA=$EX" $SE \
  setpriv --reuid=1001 --regid=1001 --clear-groups bash $T/ops_g8/supervise_g8_frozen.sh $RUN 36000 $ITERS
AUX="--collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 -E HOME=/opt/acp_home -E PATH=/usr/local/bin:/usr/bin:/bin -E CUDA_VISIBLE_DEVICES="
systemctl is-active --quiet acp-export-$RUNN || sudo systemd-run --unit acp-export-$RUNN $AUX -E RUN_NAME=$RUNN -E ACP_CODE=$RUN/code_frozen setpriv --reuid=1001 --regid=1001 --clear-groups bash $T/ops_g8/export_g8.sh
systemctl is-active --quiet acp-zwatch-$RUNN || sudo systemd-run --unit acp-zwatch-$RUNN $AUX setpriv --reuid=1001 --regid=1001 --clear-groups bash $T/code/ops/zone_stage_watch.sh $RUN
echo "$RUNN on GPU $G (CPUs ${CPUS[$G]}, NUMA $NODE): $IT0 -> $ITERS"
