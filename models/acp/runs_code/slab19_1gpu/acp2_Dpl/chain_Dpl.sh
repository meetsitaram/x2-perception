#!/bin/bash
# slab19D_pl on acp2, 1 GPU (user 2026-12-06: "find out how our changes can help with the planner now not frozen"; "Keep acp2 as well ...
# move the local runs to the acp2"). = slab19D (same code dev/slab19D/code + CODE_TREE, NIST r3 cfg dev/slab19D/cfg + GOAL_MD5, flags,
# start C ckpt_034500 sha 75a244a9, 12,000 envs as the acp2 1-GPU runs, END 37,500, ckpt + pairs every 250) except the planner TRAINS:
# ACP_SLAB_FREEZE=0 and no --freeze-planner (planner Adam lr 1e-4 Table S5, ten updates of 4,096 per iteration, as the main runs; no other
# planner flag exists; ACP_SLAB_PLOSS only logs a frozen planner's loss).
# Steps: wait for the desktop gates (dev/slab19D8/{PARITY_OK,SMOKE_OK_DESKTOP}, as for acp8) -> 10-iteration smoke runs/slab19Dpl_smoke_1gpu
# + planner weight-sum change (must change; no NaN / traceback) -> run runs/slab19Dpl_1gpu (tmux slab19Dpl_train / slab19Dpl_export).
# Usage (acp2): tmux new -d -s slab19Dpl_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19Dpl/chain_Dpl.sh"
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E8=$B/dev/slab19D8; P=$B/dev/slab19Dpl; MM=$B/runs/M_main_1gpu; R=$B/runs
PY=$HOME/acp_env/bin/python; ST=$P/chain.status; CFG=ft_s3_df_v5zb_app_rs_v3c_slab19D.json; END=${END:-37500}; . $D/START_INFO
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || ps -eo cmd | grep -qE "python -m [a]cp\.train"; }
say "chain start"
for f in $D/TESTS_OK $D/PROBE_OK; do [ -f $f ] || { say "FAILED: no $f"; exit 7; }; done
[ "$(md5sum $D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json | cut -c1-32)" = "$(cat $D/GOAL_MD5)" ] || { say "FAILED: goal md5"; exit 7; }
[ "$(sha256sum $START_CKPT | cut -c1-8)" = 75a244a9 ] || { say "FAILED: start sha"; exit 4; }
TH=$(treeh $D/code); [ "$TH" = "$(cat $D/CODE_TREE)" ] || { say "FAILED: code tree"; exit 6; }
mk(){  # mk NAME ITERS -> run folder with code, cfg, flags, args, run.sh
  local N=$R/$1
  mkdir -p $N/cfg $N/probe $N/pool_archive
  cp -a $D/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +
  cp $D/cfg/$CFG $N/cfg/$CFG; cp $D/cfg/labels_$CFG.pt $N/cfg/ 2>/dev/null
  for f in approach_state.json zone_state.json; do [ -f $(dirname $START_CKPT)/$f ] && cp $(dirname $START_CKPT)/$f $N/; done
  echo $START > $N/START_IT; cp $START_CKPT $N/latest.pt; cp $START_CKPT $N/ckpt_start.pt
  { echo "# $1 flags $(date -u +%FT%TZ): = slab19D (M_main v3 + slab19 block + GATE_FAIL=0 + C + D) + ACP_SLAB_FREEZE=0 (planner trains)"
    cat $MM/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo; cat $D/flags_slab19D.env; echo
    echo "ACP_SLAB_FREEZE=0"; echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; } > $N/flags_Dpl.env
  echo "--data $N/cfg/$CFG --run $N --envs 12000 --iters $2 --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $N/hb.json" > $N/train_args.txt
  cat > $N/run.sh <<RUN
#!/bin/bash
set -u
export SIM_REALISM_OVERRIDE=$OVR
T=$N; PY=\$HOME/acp_env/bin/python
log() { echo "\$(date -u +%FT%TZ) \$*" >> \$T/progress.log; }
rm -f \$T/DONE \$T/FAILED
( set -a; . <(grep -v '^#' \$T/flags_Dpl.env); set +a
  env | grep -E "^ACP_|^X2_" | sort > \$T/flags_used.txt
  cd \$T/code
  \$PY -m acp.realism_gate --data \$T/cfg/$CFG --run \$T >> \$T/gate.log 2>&1 || { log "REALISM GATE REFUSED"; touch \$T/FAILED; exit 3; }
  log "realism gate ok; train -> $2 (planner trains)"
  PYTHONUNBUFFERED=1 \$PY -m acp.train \$(cat \$T/train_args.txt) >> \$T/train.out 2>&1
  rc=\$?; log "train exit \$rc"; [ \$rc = 0 ] && touch \$T/DONE || touch \$T/FAILED )
RUN
}
# 1. smoke: 10 iterations, the planner must change
S=$R/slab19Dpl_smoke_1gpu
if [ ! -f $P/SMOKE_OK ]; then
  if [ -e $S ] && [ ! -f $S/DONE ] && [ ! -f $S/FAILED ] && tmux has-session -t slab19Dplsmk_train 2>/dev/null; then say "smoke already running: waiting for it"
  else
    busy && { say "FAILED: GPU busy"; exit 2; }
    [ -e $S ] && mv $S $B/_trash/slab19Dpl_smoke_1gpu_$(date -u +%H%M) 2>/dev/null
    mk slab19Dpl_smoke_1gpu $((START + 10)); say "smoke start"
    tmux new-session -d -s slab19Dplsmk_train "HOME=$HOME bash $S/run.sh"
  fi
  while [ ! -f $S/DONE ] && [ ! -f $S/FAILED ]; do sleep 20; done
  [ -f $S/DONE ] || { say "FAILED smoke ($S/train.out, gate.log)"; exit 1; }
  grep -qiE "Traceback|\bnan\b" $S/train.out && { say "FAILED smoke: NaN / traceback in train.out"; exit 1; }
  W=$($PY - $S/ckpt_start.pt $S/latest.pt <<'PYE'
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["planner"]; c = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
b = c["planner"]; fl = [k for k in a if a[k].is_floating_point()]
sa = sum(float(a[k].double().sum()) for k in fl); sb = sum(float(b[k].double().sum()) for k in fl)
d = sum(float((a[k].double() - b[k].double()).abs().sum()) for k in fl); n = sum(a[k].numel() for k in fl)
print(f"it {c.get('it')}: planner weight sum {sa:.6f} -> {sb:.6f} (change {sb - sa:+.6f}), mean |dw| {d / n:.3e} over {n} weights" + ("" if d > 0 else " UNCHANGED"))
PYE
)
  say "smoke: $W; $(grep -o 'updates[^,]*' $S/train.out | tail -1)"
  echo "$W" | grep -q UNCHANGED && { say "FAILED: planner unchanged after 10 iterations"; exit 1; }
  echo "$W" > $P/SMOKE_OK
fi
# 2026-12-06 23:00 UTC (coordinator, user "Holding up too long"): launch on this node's own gates (realism gate in the smoke's run.sh,
# the 10-iteration planner-change smoke); the desktop smoke3 runs in parallel and its forwarder stops this run if it ends FAILED
[ -f $E8/DESKTOP_FAILED ] && { say "REFUSED: desktop smoke failed ($(cat $E8/DESKTOP_FAILED))"; exit 1; }
say "node gates passed; launching (desktop smoke3 runs in parallel as a check)"
while busy; do sleep 30; done
# 2. the run
N=$R/slab19Dpl_1gpu; [ -e $N ] && { say "FAILED: $N exists"; exit 4; }
mk slab19Dpl_1gpu $END
sed -e "s#M_main_1gpu#slab19Dpl_1gpu#g" -e "s/% 500)/% 250)/g" $MM/export_watch.sh > $N/export_watch.sh
tmux new-session -d -s slab19Dpl_train "HOME=$HOME bash $N/run.sh"; sleep 5
tmux new-session -d -s slab19Dpl_export "HOME=$HOME HANDOVER_TIMEOUT=7200 bash $N/export_watch.sh"
say "launched slab19Dpl_1gpu ($N) -> $END"
while [ ! -f $N/DONE ] && [ ! -f $N/FAILED ]; do sleep 60; done
say "run ended: $(ls $N | grep -E '^(DONE|FAILED)$')"; say "DONE"
