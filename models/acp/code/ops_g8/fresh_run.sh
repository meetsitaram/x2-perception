#!/usr/bin/env bash
# Nebius fresh run: ACP from RANDOM weights, stage 1 -> 2 -> 3, ONE data-parallel run on all 8 GPUs (LAUNCH agent, 2026-11-30 late).
# Plan of record: docs/EXPERIMENTS_4X4_LIFT.md "What next3 contains vs what the Nebius fresh run will contain" (items 1-6), USER_RULES
# 2026-11-30 late; the per-stage numbers and their reasons: ops_g8/fresh/README.md. Run on the 8-GPU node as ubuntu (sudo); every
# training / export job runs as uid 1001 (the shared filesystem's owner). Never on the desktop, never a second job on a GPU.
#
#   CODE_FROM=<staged repo code: models/acp/code + config/> BASE=fresh1 bash fresh_run.sh prepare   freeze code, build cfgs, flags, gates
#   BASE=fresh1 bash fresh_run.sh smoke        8 ranks, 30 iterations of each stage at full size; memory, s/it, ranks, export, deploy compat
#   BASE=fresh1 bash fresh_run.sh start        the chain unit acp-<BASE>-chain: stage 1 -> gate -> stage 2 -> fixed length -> stage 3
#   BASE=fresh1 bash fresh_run.sh status | stop
#
# FINE-TUNE (user 2026-12-01: "it just needs last mile fine tuning"; "Any fine tuning has to be delicate and minute alterations"):
#   CODE_FROM=<staged> MODE=finetune BASE=ft1 bash fresh_run.sh prepare   freeze code, release ckpt check, ft cfgs + gate, flags, tests
#   MODE=finetune BASE=ft1 bash fresh_run.sh smoke     8 ranks x 60 iterations from the release (pad admission needs ~50)
#   MODE=finetune BASE=ft1 bash fresh_run.sh start     unit acp-s3_ft1 (23,000 -> 23,000 + FT_LEN) + export loop + node regression loop
#   MODE=finetune BASE=ft1 bash fresh_run.sh status | stop
#   Stage 3 only, from the release training checkpoint s3_v2 23,000 (runs/s3_v2/ckpt_023000.pt, sha checked); data v5u (+ harvest if the
#   gate passes); every switch of ops/nebius_flags.env; gentle settings ACP_FT_* (acp/train.py, acp/next_terms.py; ops_g8/fresh/README.md).
#   Layout: runs/finetune_<BASE>/ (code_frozen, cfg, flags.env, init_ckpt_023000.pt), runs/s3_<BASE>, eval_g8/ft_<BASE>/regression.md.
# Layout: runs/fresh_<BASE>/ (code_frozen, cfg, flags.env, chain.log, schedule.json), runs/s1_<BASE>, runs/s2_<BASE>, runs/s3_<BASE>
# (one run dir per stage: export_pair.sh names a pair stage 3 by the "s3_" prefix). Heartbeats status/acp_s{1,2,3}_<BASE>.json.
# Units: acp-s{1,2,3}_<BASE> (trainer: code_frozen/supervise.sh, ACP_NGPU=8, torchrun, one rank per GPU pinned to its NUMA node by
# ops/dist_rank.sh), acp-<BASE>-chain (stage switches, root, aux slice), acp-export-s{2,3}_<BASE> (pairs; CPU, aux slice).
set -u
T=${T:-/mnt/filesystem-g4/tracks/acp}; U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
PY=${PY:-/opt/acp_home/acp_env/bin/python}; BASE=${BASE:?BASE=<name>, e.g. fresh1}; MODE=${MODE:-fresh}
case $MODE in fresh) F=$T/runs/fresh_$BASE;; finetune) F=$T/runs/finetune_$BASE;; *) echo "MODE=fresh|finetune"; exit 2;; esac; C=$F/code_frozen
# finetune restart with new code / flags / data without touching code_frozen (2026-12-01, ops_g8/fresh/ft_switch_r2.sh): FT_CODE (a second
# frozen code dir), FT_FLAGS (its flags file), FT_DATA (its cfg), FT_HASH (its code hash file); unset = the original run layout
C=${FT_CODE:-$C}; FL=${FT_FLAGS:-$F/flags.env}; HASHF=${FT_HASH:-$F/code_hash.txt}
# finetune: release checkpoint, length, gentle settings (README "Fine-tune"); REL_SHA = sha256 of the desktop copy of ckpt_023000.pt
FT_IT0=23000; FT_LEN=${FT_LEN:-8000}; REL_SHA=dd3ab39c0d12583fd0d9e8cff8ff67270619498f4cfb4637fed8963a3488e3cd
FT_KL=${FT_KL:-0.004}; FT_CLIP=${FT_CLIP:-0.1}; FT_ENT=${FT_ENT:-0.001}; FT_LR_MAX=${FT_LR_MAX:-1.25e-5}; FT_RAMP=${FT_RAMP:-1000}
FT_ANCHOR_W=${FT_ANCHOR_W:-0.1}; FT_PLR0=${FT_PLR0:-2.5e-5}; FT_HARVEST=${FT_HARVEST:-0.5}
ENVS=${ENVS:-96000}             # total over the 8 ranks (12,000 per GPU); ops_g8/fresh/README.md "GPU sizing"
NJMAX=${NJMAX:-450}; NCONMAX=${NCONMAX:-64}
S1_MIN=${S1_MIN:-1500}; S1_PLATEAU=${S1_PLATEAU:-2500}; S1_MAX=${S1_MAX:-4000}
U_OBS=${U_OBS:-600}; U_REW=${U_REW:-1000}; N_ANN=${N_ANN:-3750}; S2_TAIL=${S2_TAIL:-1500}
S3_LEN=${S3_LEN:-10000}; S3_EXPORT_EVERY=${S3_EXPORT_EVERY:-250}; S2_EXPORT_EVERY=${S2_EXPORT_EVERY:-1000}
HB() { echo /mnt/filesystem-g4/status/acp_$1.json; }
AUX="--collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 -E HOME=/opt/acp_home -E PATH=/usr/local/bin:/usr/bin:/bin -E CUDA_VISIBLE_DEVICES="
say() { echo "$(date -u +%FT%TZ) $*" | $U tee -a "$F/chain.log"; }

s1_args() { echo "--stage 1 --seed ${SEED:-0} --ckpt-every 250 --nconmax $NCONMAX --heartbeat $(HB s1_$BASE)"; }
s2_args() {  # $1 = stage-1 checkpoint iteration S2 (eta: obs ramps from S2+U_OBS, rew from S2+U_REW, both at 1/N_ANN)
  local a=$(( $1 + U_OBS )); local r0; r0=$(python3 -c "print(round(-($U_REW - $U_OBS) / $N_ANN, 6))")
  echo "--stage 2 --init $T/runs/s1_$BASE/ckpt_$(printf %06d "$1").pt --planner-arch attn --eta-anchor-it $a --eta-obs0 0 --eta-rew0 $r0 --n-ann $N_ANN --u-obs $U_OBS --u-rew $U_REW --replay-balance set_clip --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed ${SEED:-0} --ckpt-every 250 --nconmax $NCONMAX --heartbeat $(HB s2_$BASE)"
}
s3_args() {  # $1 = stage-2 end iteration (eta 1 carried, anchor at the switch: RECIPE 5 / ops/stage3_flags.env)
  echo "--stage 3 --init $T/runs/s2_$BASE/ckpt_$(printf %06d "$1").pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it $1 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay ${S3_REPLAY:-8000000} --rec-envs ${S3_REC_ENVS:-12000} --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed ${SEED:-0} --ckpt-every 250 --nconmax $NCONMAX --heartbeat $(HB s3_$BASE)"
}
ft_args() {  # finetune stage 3 from the release (stage-3 bookkeeping s3_start / levels / V_fs carried: no second warm-up; eta 1 as s3_v2)
  echo "--stage 3 --init $F/init_ckpt_023000.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay ${S3_REPLAY:-8000000} --rec-envs ${S3_REC_ENVS:-12000} --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed ${SEED:-0} --ckpt-every 250 --nconmax $NCONMAX --heartbeat $(HB s3_$BASE)"
}
cfg_of() { [ "$MODE" = finetune ] && { echo "${FT_DATA:-$F/cfg/ft_s3_sets.json}"; return; }; case $1 in 3) echo "$F/cfg/fresh_s3_sets.json";; *) echo "$F/cfg/fresh_s1_sets.json";; esac; }
gate() { $U bash -c "set -a; . <(grep -v '^#' $FL); set +a; cd $C && CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $1 --run $F" >> "$F/prepare.log" 2>&1; }

start_stage() {  # $1 stage, $2 run dir, $3 iterations (absolute end), $4 extra args
  local st=$1 R=$2 IT=$3 EX=$4 name; name=$(basename "$2")
  systemctl is-active --quiet "acp-$name" && { say "unit acp-$name already running"; return 1; }
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "a GPU is busy: stage $st not started"; return 1; }
  $U mkdir -p "$R"
  printf 'stage %s, %s envs over 8 ranks, to iteration %s, started %s\nDATA=%s\nEXTRA=%s\nflags %s (sha %s), code %s\n' "$st" "$ENVS" "$IT" "$(date -u +%FT%TZ)" \
    "$(cfg_of "$st")" "$EX" "$FL" "$(sha256sum "$FL" | cut -c1-12)" "$(tail -1 "$HASHF")" | $U tee -a "$R/launch_flags.txt" > /dev/null
  sudo systemd-run --unit "acp-$name" --collect -p MemoryMax=1200G -p WorkingDirectory=/tmp -E HOME=/opt/acp_home -E PATH=/usr/local/bin:/usr/bin:/bin \
    -E T="$T" -E BASE="$BASE" -E MODE="$MODE" -E ENVS="$ENVS" -E NJMAX="$NJMAX" -E PY="$PY" \
    ${FT_CODE:+-E FT_CODE=$FT_CODE} ${FT_FLAGS:+-E FT_FLAGS=$FT_FLAGS} ${FT_DATA:+-E FT_DATA=$FT_DATA} ${FT_HASH:+-E FT_HASH=$FT_HASH} \
    setpriv --reuid=1001 --regid=1001 --clear-groups bash "$C/ops_g8/fresh_run.sh" _unit "$R" "$IT" "$(cfg_of "$st")" "$EX"
  say "stage $st started: unit acp-$name, $R, to $IT"
}
start_export() {  # $1 run name, $2 every
  systemctl is-active --quiet "acp-export-$1" || sudo systemd-run --unit "acp-export-$1" $AUX -E T="$T" -E RUN_NAME="$1" -E EXPORT_EVERY="$2" \
    -E ACP_CODE="$C" -E ACP_FLAGS_FILE="$FL" -E PY="$PY" setpriv --reuid=1001 --regid=1001 --clear-groups bash "$C/ops_g8/fresh/fresh_export.sh"
}

case "${1:-}" in
_unit)  # internal (uid 1001, inside acp-s*_<BASE>): the run's flags, then the frozen supervisor (torchrun, 8 ranks)
  R=$2; IT=$3; DATA=$4; EXTRA=$5
  set -a; . <(grep -v '^#' "$FL"); set +a
  export DATA EXTRA ACP_NGPU=8 ACP_CODE="$C" ACP_HB="$(HB "$(basename "$R")")" ACP_BACKUP=0 NJMAX OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  exec bash "$C/supervise.sh" "$R" "$ENVS" "$IT";;

prepare)
  SRC=${CODE_FROM:?CODE_FROM=<staged code folder holding acp/, ops/, ops_g8/, tools/, supervise.sh and config/>}
  [ -f "$SRC/config/sim_realism.py" ] || { echo "CODE_FROM has no config/sim_realism.py (copy the repo's config/ into it)"; exit 2; }
  [ -d "$C" ] && { echo "$C exists: frozen already (new code = new BASE)"; exit 1; }
  $U mkdir -p "$F/cfg"; $U touch "$F/prepare.log"; $U chmod 666 "$F/prepare.log"   # appended to from this (ubuntu) shell too
  $U rsync -a --exclude='gear_sonic/data' --exclude='cfg' --exclude='__pycache__' --exclude='scratch' --exclude='*.pt' --exclude='data_build' --exclude='staged' "$SRC/" "$C/"
  [ -e "$C/gear_sonic/data" ] || $U ln -s "$T/code/gear_sonic/data" "$C/gear_sonic/data"
  [ -e "$C/cfg" ] || $U ln -s "$T/code/cfg" "$C/cfg"
  $U bash -c "cd $C && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > $F/code_hash.txt && echo \"combined \$(cut -d' ' -f1 $F/code_hash.txt | sha256sum | cut -c1-16)  source $SRC\" >> $F/code_hash.txt"
  if [ "$MODE" = finetune ]; then
    # release training checkpoint: iteration 23,000 and the same bytes as the desktop copy (the start of next1-3 / s4x4 / s3_all8)
    IN=""; for c in ${INIT:-} $T/runs/s3_v2/ckpt_023000.pt $T/runs/s3_all8/forked_from_ckpt_023000.pt; do [ -f "$c" ] && { IN=$c; break; }; done
    [ -n "$IN" ] || { echo "no release checkpoint (INIT=<path to s3_v2 ckpt_023000.pt>)"; exit 5; }
    SH=$(sha256sum "$IN" | cut -d' ' -f1); IT=$($U env CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$IN" | tail -1)
    [ "$IT" = "$FT_IT0" ] || { echo "$IN is iteration $IT, not $FT_IT0"; exit 5; }
    [ "$SH" = "$REL_SHA" ] || [ "${ALLOW_INIT_SHA:-0}" = 1 ] || { echo "$IN sha $SH != desktop release copy $REL_SHA (ALLOW_INIT_SHA=1 to accept)"; exit 5; }
    $U cp -p "$IN" "$F/init_ckpt_023000.pt"; echo "init $IN it $IT sha $SH" | $U tee "$F/init.txt"
    { cat "$C/ops/nebius_flags.env"; echo "# finetune (fresh_run.sh MODE=finetune): ACP_SET_W_MULT baked into the cfg weights (make_cfgs.py --finetune), so cleared"
      echo "ACP_SET_W_MULT="
      echo "# gentle fine-tune (user 2026-12-01: delicate and minute alterations; acp/train.py and acp/next_terms.py FT blocks; README Fine-tune)"
      echo "ACP_FT_KL=$FT_KL ACP_FT_CLIP=$FT_CLIP ACP_FT_ENT=$FT_ENT ACP_FT_LR_MAX=$FT_LR_MAX ACP_FT_STD_CAP=1 ACP_FT_PLR0=$FT_PLR0"
      echo "ACP_FT_RAMP=$FT_RAMP ACP_FT_IT0=$FT_IT0 ACP_FT_ANCHOR_W=$FT_ANCHOR_W ACP_FT_ANCHOR_CKPT=$F/init_ckpt_023000.pt"; } | $U tee "$F/flags.env" > /dev/null
    $U "$PY" "$C/ops_g8/fresh/make_cfgs.py" "$F/cfg" --t "$T" --finetune --ft-harvest-share "$FT_HARVEST" 2>&1 | $U tee -a "$F/prepare.log"; [ -f "$F/cfg/ft_s3_v5u.json" ] || exit 1
    # data: v5u + harvest (mix) when the realism gate passes it on the node copy, else v5u alone; MIX=0 forces v5u, MIX=1 requires the mix
    gate "$F/cfg/ft_s3_v5u.json" || { echo "SIM REALISM GATE REFUSED ft_s3_v5u.json (see $F/prepare.log)"; exit 3; }
    CH=ft_s3_v5u.json
    if [ "${MIX:-auto}" != 0 ] && [ -f "$F/cfg/ft_s3_mix.json" ]; then
      if gate "$F/cfg/ft_s3_mix.json"; then CH=ft_s3_mix.json; else echo "gate refused ft_s3_mix.json (see $F/prepare.log)"; fi
    fi
    [ "${MIX:-auto}" = 1 ] && [ "$CH" != ft_s3_mix.json ] && { echo "MIX=1 but the harvest mix is not available / refused"; exit 3; }
    $U ln -sfn "$CH" "$F/cfg/ft_s3_sets.json"; echo "data $CH" | $U tee "$F/cfg/ft_choice.txt"
    # pad_routes_test's curve check assumes no side / back phases (pad_sideback_test covers those): run it with SIDEBACK off.
    # pad_sideback_test reads deploy node.py: CODE_FROM/deploy_ref/node.py (copy of deploy/acp/acp_deploy/node.py) when staged.
    for t in acp.ft_test acp.arm_terms_test acp.pad_routes_test acp.pad_sideback_test acp.strike_release_test acp.next_terms_test acp.realism_gate_test acp.dist_test; do
      SB=""; [ $t = acp.pad_routes_test ] && SB="ACP_PAD_SIDEBACK=0"
      $U bash -c "set -a; . <(grep -v '^#' $F/flags.env); set +a; export $SB ACP_DEPLOY_NODE=$C/deploy_ref/node.py PYTHONPATH=${ACP_TOOLS_DIR:-/mnt/filesystem-g4/tools}; cd $C && CUDA_VISIBLE_DEVICES= timeout 1800 nice -n 10 $PY -m $t" >> "$F/prepare.log" 2>&1 \
        && echo "$t ok" || { echo "$t FAILED (see $F/prepare.log)"; exit 4; }
    done
    printf '{"base": "%s", "mode": "finetune", "envs": %s, "from": %s, "length": %s, "end": %s, "export_every": %s}\n' "$BASE" "$ENVS" "$FT_IT0" "$FT_LEN" "$((FT_IT0 + FT_LEN))" "$S3_EXPORT_EVERY" | $U tee "$F/schedule.json" > /dev/null
    $U touch "$F/PREPARED"; echo "prepared $F (finetune, data $CH)"; head -60 "$F/cfg/ft_cfgs_report.json"; exit 0
  fi
  # flags: ops/nebius_flags.env (incl. the POOL and STRIKE+PAD agents' switches, merged there last) + the fresh run's own line
  { cat "$C/ops/nebius_flags.env"; echo "# fresh run (fresh_run.sh): the stage-1/2 cfg weights are final, so the old focus multiplier is cleared"; echo "ACP_SET_W_MULT="; } | $U tee "$F/flags.env" > /dev/null
  $U "$PY" "$C/ops_g8/fresh/make_cfgs.py" "$F/cfg" --t "$T" ${REF3:+--ref3 $REF3} || exit 1
  # the realism gate on every stage's data with the run's flags (solid objects, contact, strike, speed; refuses -> no start)
  for st in 1 3; do
    $U bash -c "set -a; . <(grep -v '^#' $F/flags.env); set +a; cd $C && CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $(cfg_of $st) --run $F" >> "$F/prepare.log" 2>&1 \
      || { echo "SIM REALISM GATE REFUSED stage $st cfg (see $F/prepare.log)"; exit 3; }
  done
  # CPU unit tests of the switched-on terms (no GPU)
  for t in acp.arm_terms_test acp.pad_routes_test acp.pad_sideback_test acp.strike_release_test acp.next_terms_test acp.realism_gate_test acp.dist_test; do
    $U bash -c "set -a; . <(grep -v '^#' $F/flags.env); set +a; cd $C && CUDA_VISIBLE_DEVICES= timeout 1800 nice -n 10 $PY -m $t" >> "$F/prepare.log" 2>&1 \
      && echo "$t ok" || { echo "$t FAILED (see $F/prepare.log)"; exit 4; }
  done
  python3 - "$F/schedule.json" <<EOF
import json, sys
json.dump(dict(base="$BASE", envs=$ENVS, s1=dict(min=$S1_MIN, plateau_min=$S1_PLATEAU, max=$S1_MAX),
               s2=dict(u_obs=$U_OBS, u_rew=$U_REW, n_ann=$N_ANN, tail=$S2_TAIL, length=$U_REW + $N_ANN + $S2_TAIL),
               s3=dict(length=$S3_LEN, export_every=$S3_EXPORT_EVERY)), open("/tmp/fresh_schedule_$BASE.json", "w"), indent=1)
EOF
  $U cp "/tmp/fresh_schedule_$BASE.json" "$F/schedule.json"; $U touch "$F/PREPARED"; echo "prepared $F"; cat "$F/cfg/fresh_cfgs_report.json" | head -40;;

smoke)  # the integrated smoke test (coordinator starts it once the node is up): ~30 iterations per stage at full size, 8 ranks
  [ -f "$F/PREPARED" ] || { echo "run prepare first"; exit 1; }
  SM=$T/runs/smoke_$BASE; $U mkdir -p "$SM"; N=${SMOKE_IT:-30}; $U touch "$SM/export.log"; $U chmod 666 "$SM/export.log"   # written from this shell
  if [ "$MODE" = finetune ]; then   # 8 ranks x 60 iterations from the release; ramp 30 its so every new term runs at full weight by the end
    N=${SMOKE_IT:-60}; R=$SM/s3_ft; $U mkdir -p "$R"; END=$((FT_IT0 + N))
    EXS=$(ft_args | sed "s|--heartbeat [^ ]*|--heartbeat $R/hb.json|; s|--ckpt-every 250|--ckpt-every 10|")
    $U bash -c "set -a; . <(grep -v '^#' $F/flags.env); set +a; export ACP_FT_RAMP=${SMOKE_RAMP:-30} ACP_DIST_DEBUG=1 ACP_NGPU=8 ACP_CODE=$C ACP_HB=$R/hb.json ACP_BACKUP=0 DATA=$(cfg_of 3) EXTRA='$EXS' NJMAX=$NJMAX; \
      timeout 9000 bash $C/supervise.sh $R $ENVS $END" > /dev/null 2>&1 &
    p=$!; peak=0
    while kill -0 $p 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$m" -gt "$peak" ] && peak=$m; sleep 15; done
    echo "finetune peak GPU memory (max over GPUs) ${peak} MiB" | $U tee -a "$SM/smoke_report.txt"
    [ -f "$R/ckpt_$(printf %06d $END).pt" ] || { echo "SMOKE FAILED ($R/train.out)"; exit 1; }
    $U env ENVS=$ENVS python3 "$C/ops_g8/fresh/ft_smoke_check.py" "$R" | $U tee -a "$SM/smoke_report.txt"
    P=$SM/pair; $U mkdir -p "$P"
    $U env PAIR_OUT="$P" ACP_CODE="$C" ACP_FLAGS_FILE="$F/flags.env" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 bash "$C/ops/export_pair.sh" "$R" "$END" > "$SM/export.log" 2>&1 \
      && echo "export ok" | $U tee -a "$SM/smoke_report.txt" || echo "EXPORT FAILED ($SM/export.log)" | $U tee -a "$SM/smoke_report.txt"
    echo "smoke done: $SM/smoke_report.txt (deploy compat: test_deploy_compat.py on the pair once tracker.onnx is built)"; cat "$SM/smoke_report.txt"; exit 0
  fi
  sm() { # $1 stage, $2 dir, $3 end, $4 args
    $U bash -c "set -a; . <(grep -v '^#' $F/flags.env); set +a; export ACP_DIST_DEBUG=1 ACP_NGPU=8 ACP_CODE=$C ACP_HB=$2/hb.json ACP_BACKUP=0 DATA=$(cfg_of $1) EXTRA='$4 --ckpt-every 10' NJMAX=$NJMAX; \
      timeout 7200 bash $C/supervise.sh $2 $ENVS $3" > /dev/null 2>&1 &
    local p=$!; local peak=0
    while kill -0 $p 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$m" -gt "$peak" ] && peak=$m; sleep 15; done
    echo "stage $1 peak GPU memory (max over GPUs) ${peak} MiB" | $U tee -a "$SM/smoke_report.txt"
  }
  sm 1 "$SM/s1" $N "--stage 1 --seed 0 --nconmax $NCONMAX --heartbeat $SM/s1/hb.json"
  [ -f "$SM/s1/ckpt_$(printf %06d $N).pt" ] || { echo "SMOKE FAILED stage 1 ($SM/s1/train.out)"; exit 1; }
  $U ln -sfn "$SM/s1" "$T/runs/s1_smk_$BASE"   # s2_args reads runs/s1_<base>
  sm 2 "$SM/s2" $((2 * N)) "$(BASE=smk_$BASE; s2_args $N | sed "s|--heartbeat [^ ]*|--heartbeat $SM/s2/hb.json|")"
  [ -f "$SM/s2/ckpt_$(printf %06d $((2 * N))).pt" ] || { echo "SMOKE FAILED stage 2 ($SM/s2/train.out)"; exit 1; }
  $U ln -sfn "$SM/s2" "$T/runs/s2_smk_$BASE"
  sm 3 "$SM/s3_smk" $((3 * N)) "$(BASE=smk_$BASE; s3_args $((2 * N)) | sed "s|--heartbeat [^ ]*|--heartbeat $SM/s3_smk/hb.json|; s|--s3-warmup 500|--s3-warmup 5|")"
  [ -f "$SM/s3_smk/ckpt_$(printf %06d $((3 * N))).pt" ] || { echo "SMOKE FAILED stage 3 ($SM/s3_smk/train.out)"; exit 1; }
  $U rm -f "$T/runs/s1_smk_$BASE" "$T/runs/s2_smk_$BASE"
  # checks the smoke must confirm (README "Smoke test"): throughput, overflow lines, rank agreement, no traceback, export + compat
  for st in s1 s2 s3_smk; do
    $U env ENVS=$ENVS python3 - "$SM/$st" <<'EOF' | $U tee -a "$SM/smoke_report.txt"
import json, os, re, sys
d = sys.argv[1]; rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if l.strip()]
txt = open(os.path.join(d, "train.out"), errors="ignore").read()
eps = [r["env_steps_per_s"] for r in rows[5:] if r.get("env_steps_per_s")]
envs = int(os.environ.get("ENVS", "96000"))
print(os.path.basename(d), "rows", len(rows), "env-steps/s", int(sum(eps) / len(eps)) if eps else "n/a",
      "s/it", round(envs * 24 / (sum(eps) / len(eps)), 2) if eps else "n/a", "gpu_mem_gb(rank0) max", max([r.get("gpu_mem_gb") or 0 for r in rows] or [0]),
      "overflow lines", len(re.findall(r"(?i)overflow|nconmax|njmax", txt)), "tracebacks", txt.count("Traceback"),
      "dist mismatch", len(re.findall(r"(?i)drifted|mismatch", txt)), "NaN", txt.count("nan,") + txt.count(" nan "))
EOF
  done
  P=$SM/pair; $U mkdir -p "$P"
  $U env PAIR_OUT="$P" ACP_CODE="$C" ACP_FLAGS_FILE="$F/flags.env" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 bash "$C/ops/export_pair.sh" "$SM/s3_smk" $((3 * N)) > "$SM/export.log" 2>&1 \
    && echo "export ok" | $U tee -a "$SM/smoke_report.txt" || echo "EXPORT FAILED ($SM/export.log)" | $U tee -a "$SM/smoke_report.txt"
  echo "smoke done: $SM/smoke_report.txt (deploy compat: run ops_g8/fresh/test_deploy_compat.py on the pair after node_score_loop builds tracker.onnx)"
  cat "$SM/smoke_report.txt";;

start)
  [ -f "$F/PREPARED" ] || { echo "run prepare (and smoke) first"; exit 1; }
  if [ "$MODE" = finetune ]; then   # one stage, fixed length; exports every 250; node regression loop vs the release
    start_stage 3 "$T/runs/s3_$BASE" "$((FT_IT0 + FT_LEN))" "$(ft_args)" || exit 1
    start_export "s3_$BASE" "$S3_EXPORT_EVERY"
    systemctl is-active --quiet "acp-ftscore-$BASE" || sudo systemd-run --unit "acp-ftscore-$BASE" --collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 \
      -E T="$T" -E BASE="$BASE" -E ACP_CODE="$C" bash "$C/ops_g8/fresh/ft_score.sh"
    echo "finetune started: acp-s3_$BASE ($FT_IT0 -> $((FT_IT0 + FT_LEN))), acp-export-s3_$BASE, acp-ftscore-$BASE; regression $T/eval_g8/ft_$BASE/regression.md"; exit 0
  fi
  systemctl is-active --quiet "acp-$BASE-chain" && { echo "chain running"; exit 1; }
  sudo systemd-run --unit "acp-$BASE-chain" $AUX -E T="$T" -E BASE="$BASE" -E PY="$PY" -E ENVS="$ENVS" bash "$C/ops_g8/fresh_run.sh" _chain
  echo "chain unit acp-$BASE-chain started; log $F/chain.log";;

_chain)  # internal (root, aux slice): stage switches; restartable (state in schedule.json / chain_state)
  ST=$F/chain_state; [ -f "$ST" ] || echo "s1 0" > "$ST"
  while true; do
    read -r STAGE ARG < "$ST"
    case $STAGE in
    s1)
      R=$T/runs/s1_$BASE
      systemctl is-active --quiet "acp-s1_$BASE" || [ -f "$R/STOP" ] || start_stage 1 "$R" "$S1_MAX" "$(s1_args)" || { sleep 300; continue; }
      for CK in $(ls "$R"/ckpt_*.pt 2>/dev/null | sort); do
        IT=$((10#$(basename "$CK" .pt | cut -d_ -f2))); [ $((IT % 250)) -ne 0 ] && continue; [ "$IT" -le "${ARG:-0}" ] && continue
        G=$($U "$PY" "$C/ops_g8/fresh/gate_s1.py" "$R" "$(cfg_of 1)" "$IT" --min "$S1_MIN" --plateau-min "$S1_PLATEAU" --max "$S1_MAX" 2>&1 | tail -1)
        echo "$G" | $U tee -a "$F/gate_s1.jsonl" > /dev/null; echo "s1 $IT" > "$ST"; ARG=$IT
        if echo "$G" | grep -q '"switch": true'; then
          say "stage 1 -> 2 at $IT: $(echo "$G" | python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["why"])')"
          $U touch "$R/STOP"; while systemctl is-active --quiet "acp-s1_$BASE"; do sleep 20; done
          echo "s2 $IT" > "$ST"; break
        fi
      done;;
    s2)
      S2=$ARG; END=$((S2 + U_REW + N_ANN + S2_TAIL)); R=$T/runs/s2_$BASE
      [ -f "$R/ckpt_$(printf %06d $END).pt" ] && ! systemctl is-active --quiet "acp-s2_$BASE" && { say "stage 2 complete at $END (eta_rew 1 since $((S2 + U_REW + N_ANN)))"; echo "s3 $END" > "$ST"; continue; }
      systemctl is-active --quiet "acp-s2_$BASE" || [ -f "$R/STOP" ] || { start_stage 2 "$R" "$END" "$(s2_args "$S2")" && start_export "s2_$BASE" "$S2_EXPORT_EVERY"; } || { sleep 300; continue; };;
    s3)
      S3=$ARG; END=$((S3 + S3_LEN)); R=$T/runs/s3_$BASE
      [ -f "$R/ckpt_$(printf %06d $END).pt" ] && ! systemctl is-active --quiet "acp-s3_$BASE" && { say "stage 3 complete at $END"; echo "done $END" > "$ST"; exit 0; }
      systemctl is-active --quiet "acp-s3_$BASE" || [ -f "$R/STOP" ] || { start_stage 3 "$R" "$END" "$(s3_args "$S3")" && start_export "s3_$BASE" "$S3_EXPORT_EVERY"; } || { sleep 300; continue; };;
    done) exit 0;;
    esac
    [ -f "$F/STOP" ] && { say "chain STOP file"; exit 0; }
    sleep 120
  done;;

status)
  [ "$MODE" = finetune ] && { cat "$F/cfg/ft_choice.txt" 2>/dev/null; systemctl is-active --quiet "acp-s3_$BASE" && echo "acp-s3_$BASE running: $(tail -1 "$T/runs/s3_$BASE/metrics.jsonl" 2>/dev/null | cut -c1-160)"
    tail -1 "$T/eval_g8/ft_$BASE/regression.jsonl" 2>/dev/null; exit 0; }
  cat "$F/chain_state" 2>/dev/null; tail -5 "$F/chain.log" 2>/dev/null; tail -1 "$F/gate_s1.jsonl" 2>/dev/null | cut -c1-300
  for s in s1 s2 s3; do systemctl is-active --quiet "acp-${s}_$BASE" && echo "acp-${s}_$BASE running: $(tail -1 "$T/runs/${s}_$BASE/metrics.jsonl" 2>/dev/null | cut -c1-160)"; done;;

stop)  # the chain stops switching; the running stage stops at its next check (supervisor STOP file); checkpoints stay
  [ "$MODE" = finetune ] && { $U touch "$T/runs/s3_$BASE/STOP"; sudo systemctl stop "acp-ftscore-$BASE" 2>/dev/null; echo "STOP written (s3_$BASE; export loop left running for the last pairs)"; exit 0; }
  $U touch "$F/STOP"; for s in s1 s2 s3; do [ -d "$T/runs/${s}_$BASE" ] && systemctl is-active --quiet "acp-${s}_$BASE" && $U touch "$T/runs/${s}_$BASE/STOP"; done
  echo "STOP written";;
*) sed -n 2,27p "$0"; exit 1;;
esac
