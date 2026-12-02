#!/usr/bin/env bash
# s3_ft1 restart "pqv2" (planner feedback; user GO 2026-12-01: "lets start the main run on the 8 gpu node as well. we can always get back
# to starting from whatever we have right now if things go bad"). Only change vs the running datafix restart (code_df / flags_df.env /
# cfg/ft_s3_df.json, data v5z): acp/pool.py, planner.py, train.py, env.py, zones.py with the planner-feedback switches ON:
#   ACP_POOL_ADMIT=age (a walk in the noise band of its route's worst kept walk replaces the oldest non-best one), ACP_POOL_NEWEST=1 (newest
#   walk slot per route), ACP_POOL_REBAL=1 + ACP_POOL_ARCH_K=2 + ACP_POOL_ARCH_MAX=6e6 (archive: 2 best + newest per route, eviction worst /
#   oldest first), ACP_POOL_QV2=1 (reward-aligned walk score), ACP_POOL_WMODE=adv (planner samples weighted exp(2 (route mean Q - Q))),
#   ACP_POOL_WALKLOG (one JSON line per handed walk, one file per rank). Everything else as flags_df.env (LR 2.5e-5, ARCH_SHARE 0.2).
# Extended (user 2026-12-01, official course ~90 % finished, 0 bump-free runs: "that warrants adding our new features and starting
# training with those"), each a flag or a data switch:
#   ACP_SEEN_FOOTMAX=1 (seen height = max over the 10 cm map cell; route_seen maps are rebuilt at every start, no cache)
#   arm weights ACP_ARM_STYLE_W 1.0 -> 3, ACP_ARM_POSE_W 0.5 -> 3, ACP_ARM_WALL_W 0.5 -> 2 (arm terms ~5 % of weighted move2goal, live
#   metrics 28,800-29,000: raw style 0.185 / pose 0.031 / wall 0.004 per step vs weighted move2goal 0.251)
#   WALL_STATIONS=0 by default (user 2026-12-01: wall-station routes "not important right now"; WALL_STATIONS=1 at prepare adds them)
#   BEAM_PILE=1 (data: ext_beam_pile re-imported with the final solid_prims as v5zb; dropped automatically if its import or the gate fails)
# The running unit, code_df, code_frozen, flags_df.env and the cfg are never modified: pqv2 has its own code dir (code_pqv2), flags, cfg.
#
#   CODE_FROM=<staged code> bash ft_switch_pqv2.sh prepare   CPU only: code_pqv2, flags_pqv2, gates, tests, data check, 2-rank CPU smoke
#   bash $F/code_pqv2/ops_g8/fresh/ft_switch_pqv2.sh go       detached: waits for the next checkpoint, stops acp-s3_ft1 (STOP), makes that
#                                                             checkpoint latest.pt, starts acp-s3_ft1 with pqv2 (log $F/switch_pqv2.log)
#   bash ... status
# Fallback (back to the datafix restart from the switch checkpoint N; ckpt_N and latest_pre_pqv2.pt are kept):
#   touch $R/STOP; wait for the unit to stop; cp $R/ckpt_N.pt $R/latest.pt; mv $R/pool_archive $R/pool_archive_pqv2;
#   cp -al $R/pool_archive_pre_pqv2 $R/pool_archive (code_df cannot index walks of the appended routes); rm $R/STOP;
#   MODE=finetune BASE=ft1 FT_CODE=$F/code_df FT_FLAGS=$F/flags_df.env FT_DATA=$F/cfg/ft_s3_df.json FT_HASH=$F/code_hash_df.txt bash $F/code_df/ops_g8/fresh_run.sh start
#   (with the beam pile / wall stations the pqv2 archive also holds walks of the appended routes: code_df never draws them, harmless)
#   (the archive files written by pqv2 carry an extra "meta" key; code_df ignores it and reads the 4-tuple table)
set -u
T=${T:-/mnt/filesystem-g4/tracks/acp}; F=$T/runs/finetune_ft1; R=$T/runs/s3_ft1; P=$T/runs/ft1_pqv2_prep
U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
PY=${PY:-/opt/acp_home/acp_env/bin/python}
TG=pqv2; C2=$F/code_$TG; C0=$F/code_df; FL0=$F/flags_df.env; FL2=$F/flags_$TG.env; CFG0=$F/cfg/ft_s3_df.json; CFG2=$F/cfg/ft_s3_$TG.json; H2=$F/code_hash_$TG.txt
# FEATURES=0 (default; user 2026-12-01 18:3x: "lets save time and focus on the planner feedback. because if that doesn't work, all the
# other changes are useless"): planner feedback ONLY - same data v5z and cfg/ft_s3_df.json as live, arm weights and seen height as live.
# FEATURES=1: + ACP_SEEN_FOOTMAX=1, arm weights 3/3/2, beam pile (v5zb, if its gate passes), WALL_STATIONS=1 optional.
FEATURES=${FEATURES:-0}
WALL_STATIONS=${WALL_STATIONS:-0}; BEAM_PILE=${BEAM_PILE:-$FEATURES}
if [ "$FEATURES" = 1 ]; then ARM_W="ACP_ARM_STYLE_W=3 ACP_ARM_POSE_W=3 ACP_ARM_WALL_W=2"; NDIFF=5; else ARM_W="ACP_ARM_STYLE_W=1.0 ACP_ARM_POSE_W=0.5 ACP_ARM_WALL_W=0.5"; NDIFF=2; CFG2=$CFG0; fi
MK=PQV2_PREPARED; FK=PQV2_FAILED
L=$P/prepare_$TG.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
die() { say "FAILED: $*"; echo "$*" | $U tee "$P/$FK" > /dev/null; exit 1; }
inc() {  # a command as the track user with the pqv2 flags, in code_pqv2, CPU only, no override switches
  $U bash -c "set -a; . <(grep -v '^#' $FL2); set +a; unset ACP_ALLOW_SEEN_MISMATCH ACP_ALLOW_HFIELD ACP_REALISM_OVERRIDE ACP_POOL_WALKLOG; export CUDA_VISIBLE_DEVICES= PYTHONPATH=${ACP_TOOLS_DIR:-/mnt/filesystem-g4/tools}:$C2 ACP_DEPLOY_NODE=$C2/deploy_ref/node.py OMP_NUM_THREADS=8; cd $C2 && nice -n 19 taskset -c 64-95 $*"
}
EXTRA_FLAGS="ACP_SEEN_FOOTMAX=1"
# temporary pause (user 2026-12-01: "lets focus on main tiles and pause on the home tiles - indoors, corridors, outdoors - wont hurt and
# we will learn much faster if it works or fails. we can resume them back later"): goal family weight 0 for the home / corridor tiles
FAMW_FLAGS="ACP_GOAL_FAM_W=ext_homes:0,ext_street_front:0,ext_tight_spots:0,corridor:0"
PQV2_FLAGS="ACP_POOL_ADMIT=age ACP_POOL_NEWEST=1 ACP_POOL_REBAL=1 ACP_POOL_ARCH_K=2 ACP_POOL_ARCH_MAX=6e6 ACP_POOL_QV2=1 ACP_POOL_WMODE=adv ACP_POOL_WALKLOG=$R/walks/walks_rank{rank}.jsonl"

case "${1:-}" in
prepare)
  SRC=${CODE_FROM:?CODE_FROM=<staged code: code_df + the planner-feedback files>}
  [ -f "$SRC/acp/pool_feedback_test.py" ] || { echo "CODE_FROM has no acp/pool_feedback_test.py"; exit 2; }
  $U mkdir -p "$P"; $U chmod 777 "$P"; $U rm -f "$P/$FK" "$F/$MK"; : >> "$L"
  [ -d "$C2" ] && [ "${REFREEZE:-0}" != 1 ] && die "$C2 exists (REFREEZE=1 to replace it before the switch)"
  # 1. code_pqv2 = code_df with the staged files; symlinks (cfg, gear_sonic/data) as in code_df
  $U rsync -a --delete "$C0/" "$C2/" || die "copy code_df"
  $U rsync -a --exclude='__pycache__' "$SRC/" "$C2/" || die "overlay staged files"
  CH=$(cd "$C2" && $U bash -c "diff -rq --exclude=__pycache__ $C0 $C2" | sed "s#$C0/##; s#$C2/##" | tr '\n' ';')
  say "code_pqv2 = code_df + staged: $CH"
  $U bash -c "cd $C2 && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > $H2 && echo \"combined \$(cut -d' ' -f1 $H2 | sha256sum | cut -c1-16)  code_df + planner feedback (pqv2)\" >> $H2"
  say "code_pqv2 frozen: $(tail -1 $H2)"
  # 2. flags_pqv2.env = flags_df.env + the planner-feedback switches, nothing else (checked)
  { echo "# pqv2 restart (2026-12-01, ops_g8/fresh/ft_switch_pqv2.sh, user GO): flags_df.env + the planner-feedback switches (acp/pool.py header); nothing else changed"
    $U sed "s/ACP_ARM_STYLE_W=1.0 ACP_ARM_POSE_W=0.5 ACP_ARM_WALL_W=0.5/$ARM_W/" "$FL0"
    [ "$FEATURES" = 1 ] && { echo "# seen height = max over the map cell footprint (2026-12-01; thin obstacles no longer flicker in the planner map / tracker scan)"; echo "$EXTRA_FLAGS"; }
    echo "# planner feedback (2026-12-01): near-tie admission, newest slot, archive rebalance (2 best + newest per route), reward-aligned score v2, advantage weights, walk log"
    echo "$PQV2_FLAGS"
    echo "# TEMPORARY PAUSE (user 2026-12-01): home / outdoor / tight-spot / corridor goal tiles get 0 goal episodes; every other family 1"
    echo "# (equal shares). Resume: delete the next line. Pad routes keep flat_turns and ext_slopes (ACP_PAD_FAMS) and every family up to level 4."
    echo "$FAMW_FLAGS"
  } | $U tee "$FL2" > /dev/null
  diff <($U grep -v '^#' "$FL0") <($U grep -v '^#' "$FL2") | tee -a "$L"
  nd=$(diff <($U grep -v '^#' "$FL0") <($U grep -v '^#' "$FL2") | grep -c '^[<>]')
  [ "$nd" = "$NDIFF" ] || die "flags_pqv2.env differs from flags_df.env in $nd diff lines, expected $NDIFF"
  $U grep -q "$ARM_W" "$FL2" || die "arm weights not set"
  $U grep -v '^#' "$FL2" | grep -q "ACP_FT_LR_MAX=2.5e-5" && $U grep -v '^#' "$FL2" | grep -q "ACP_POOL_ARCH_SHARE=0.2" && [ "$($U grep -v '^#' "$FL2" | grep -c "ACP_GOAL_FAM_W")" = 1 ] || die "LR / ARCH_SHARE / family weights not as planned"
  # 3. data: beam pile (v5zb import with the final solid_prims) and wall stations, appended after the v5z routes in order
  mkdata() {  # mkdata <tag> <base goal tiles> <split-beam 0/1> -> GT2, CFG2 (cfg = ft_s3_df.json with these rasters / tiles / wall slots)
    DTAG=$1; GB=$2; GT2=$T/data/goals/goal_tiles_${1}_ft.json
    HW=$T/data/clips/hmap_ext_${1}_40mm.npz; HWP=$T/data/clips/hmap_ext_${1}_phys_40mm.npz
    WSL=$($PY -c "import json; print(json.load(open('$CFG0'))['wall_slots'])")
    IMP=$T/runs/ft1_r2_prep/track_$1/data/cfg/stage3${1}_sets.json                 # import_v5w.sh works in ft1_r2_prep
    [ -f "$IMP" ] && WSL=$($PY -c "import json; print(max($WSL, json.load(open('$IMP'))['wall_slots']))")
    inc "env WST_SHARE=$([ "$WALL_STATIONS" = 1 ] && echo 0.05 || echo 0) WST_WALL_SLOTS=$WSL $PY tools/wall_stations.py --base $GB $([ "$3" = 1 ] && echo --split-beam) --hmap $HW --phys $HWP --out $GT2" >> "$L" 2>&1 || return 1
    say "goal tiles $GT2: $($PY -c "import json; r=json.load(open('$GT2.report.json')); print({k: r.get(k) for k in ('beam_pile_routes', 'wall_station_routes', 'expected_share_of_drawn_goal_routes', 'dist_m', 'leaving_by_turn', 'heading_err_max_rad', 'refused_by_solid_audit', 'tiles_total')})")"
    $U "$PY" "$C2/tools/ft_r2_make_cfg.py" "$CFG0" "$CFG2" "$GT2" "$WSL" "$1" >> "$L" 2>&1 || return 1
  }
  BP=0; DTAG=v5z; GT2=$T/data/goals/goal_tiles_v5z.json; WSL=$($PY -c "import json; print(json.load(open('$CFG0'))['wall_slots'])")
  if [ "$FEATURES" = 0 ]; then
    inc "$PY -m acp.realism_gate --data $CFG2 --run $P" >> "$L" 2>&1 || die "REALISM GATE REFUSED $CFG2 (see $L)"
  elif [ "$BEAM_PILE" = 1 ]; then
    if [ ! -f "$T/data/goals/goal_tiles_v5zb.json" ]; then
      say "importing v5zb = v5z + ext_beam_pile, final solid_prims (CPU)"
      TAG=v5zb SKIP=ext_stepping_stones,ext_loose_debris,ext_gauntlet FIX=$C2/tools/solid_prims.py bash $C2/ops_g8/fresh/import_v5w.sh >> "$L" 2>&1   # (it publishes with its own sudo)
    fi
    if [ -f "$T/data/goals/goal_tiles_v5zb.json" ] && mkdata v5zb "$T/data/goals/goal_tiles_v5zb.json" 1 && \
       inc "$PY -m acp.realism_gate --data $CFG2 --run $P" >> "$L" 2>&1; then BP=1; say "beam pile IN: v5zb import and gate passed"
    else say "beam pile OUT: v5zb import, its goal tiles or the gate failed (see $L); continuing with v5z"; fi
  fi
  if [ "$FEATURES" = 1 ] && [ "$BP" = 0 ]; then
    mkdata v5z "$T/data/goals/goal_tiles_v5z.json" 0 || die "wall stations / cfg on v5z"
    inc "$PY -m acp.realism_gate --data $CFG2 --run $P" >> "$L" 2>&1 || die "REALISM GATE REFUSED $CFG2 (see $L)"
  fi
  echo "BEAM_PILE_IN=$BP DATA=$DTAG GT=$GT2 WALL_SLOTS=$WSL" | $U tee "$P/data_choice.txt" > /dev/null
  say "realism gate passed: $(grep sim_realism_summary $P/launch_flags.txt | tail -1 | cut -c1-400)"
  grep "^seen_phys\|^solid_objects\|riser" "$P/launch_flags.txt" | tail -3 | cut -c1-300 | tee -a "$L"
  # 4. CPU tests: the datafix set + the planner-feedback test
  for t in "-m acp.pool_feedback_test" "-m acp.seen_footmax_test" "-m acp.crash_fix_test" "tools/riser_fix_test.py" "-m acp.terrain_quat_test" "-m acp.ft_test" "-m acp.arm_terms_test" \
           "-m acp.pad_routes_test" "-m acp.pad_sideback_test" "-m acp.strike_release_test" "-m acp.next_terms_test" "-m acp.realism_gate_test" "-m acp.dist_test"; do
    SB=""; [ "$t" = "-m acp.pad_routes_test" ] && SB="ACP_PAD_SIDEBACK=0"
    # unit tests build their own synthetic families: the run's family pause (ACP_GOAL_FAM_W) is not theirs (famw_check below tests it)
    inc "env -u ACP_GOAL_FAM_W $SB timeout 1800 $PY $t" >> "$L" 2>&1 && say "test $t ok" || die "test $t (see $L)"
  done
  # 5. data check (as datafix: v5z, no beam pile, no wall stations)
  inc "env EXPECT_BEAM=$BP EXPECT_WST=$([ "$FEATURES" = 1 ] && echo $WALL_STATIONS || echo 0) $PY tools/ft_r2_data_check.py $CFG2 $CFG0 $T/data/goals/goal_tiles_v5z.json" > "$P/data_check.json" 2>> "$L" || die "data check: $(tail -c 600 $P/data_check.json)"
  say "data check: $(tail -1 $P/data_check.json | cut -c1-600)"
  # 5b. family pause: the goal-env family pattern as env.py builds it (ACP_GOAL_FAM_W) -> paused families 0 envs, the others equal
  inc "$PY tools/famw_check.py $T/data/goals/goal_tiles_v5z.json ext_homes ext_street_front ext_tight_spots corridor" >> "$L" 2>&1 \
    && say "family pause: $(grep 'goal envs per family\|^ok: paused' $L | tail -2 | tr '\n' ' ' | cut -c1-600)" || die "family pause check"
  # 6. CPU training smoke: 2 gloo ranks x 16 envs, 3 iterations from the newest s3_ft1 checkpoint, pqv2 code / flags, a copy of rank 0's archive
  SM=$P/smoke; $U rm -rf "$SM"; $U mkdir -p "$SM/pool_archive"; CK=$(ls "$R"/ckpt_*.pt | sort | tail -1); IT=$(basename "$CK" .pt); IT=$((10#${IT#ckpt_}))
  $U cp -p "$CK" "$SM/init.pt"; END=$((IT + 3))
  $U bash -c "set -a; . <(grep -v '^#' $FL2); set +a; export ACP_POOL_WALKLOG=$SM/walks_rank{rank}.jsonl CUDA_VISIBLE_DEVICES= ACP_DIST_BACKEND=gloo ACP_SMOKE_PREFILL=2000 OMP_NUM_THREADS=4 PYTHONPATH=${ACP_TOOLS_DIR:-/mnt/filesystem-g4/tools}:$C2 ACP_RANK_LOG_DIR=$SM \
    ACP_TRAIN_ARGS='--data $CFG2 --run $SM --device cpu --njmax 450 --heartbeat $SM/hb.json --ckpt-every 1 --resume --stage 3 --init $SM/init.pt --envs 16 --iters $END --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 100000 --rec-envs 16 --probe-envs 4 --gate-signal probe --ramp-gate 0'; \
    cd $C2 && timeout 5400 nice -n 19 taskset -c 64-95 $(dirname $PY)/torchrun --standalone --nproc_per_node 2 --no-python bash -c \
    'export ACP_DIST=1; if [ \"\$RANK\" -gt 0 ]; then exec \"\$0\" -m acp.train \$ACP_TRAIN_ARGS >> \"\$ACP_RANK_LOG_DIR/rank\$RANK.out\" 2>&1; fi; exec \"\$0\" -m acp.train \$ACP_TRAIN_ARGS' $PY >> $SM/train.out 2>&1" \
    || die "CPU training smoke (see $SM/train.out)"
  [ -f "$SM/ckpt_$(printf %06d $END).pt" ] || die "smoke wrote no ckpt_$(printf %06d $END).pt"
  grep -q "Traceback" "$SM/train.out" "$SM"/rank*.out 2>/dev/null && die "traceback in the smoke logs"
  grep -q "planner feedback: admit age" "$SM/train.out" || die "smoke: the planner-feedback line is missing"
  [ "$BP" = 0 ] || grep -q "ext_beam_pile" "$SM/train.out" || die "smoke: ext_beam_pile not among the families"
  grep -m8 "^\[ft\]\|^\[stage 3\]\|^\[pool\]\|^\[data\] goal tiles" "$SM/train.out" | cut -c1-300 | tee -a "$L"
  $U touch "$F/$MK"; say "$MK (go: bash $C2/ops_g8/fresh/ft_switch_pqv2.sh go)";;

go)
  [ -f "$F/$MK" ] || { echo "not prepared ($F/$MK missing)"; exit 1; }
  systemctl is-active --quiet acp-s3_ft1 || { echo "acp-s3_ft1 is not running: nothing to switch"; exit 1; }
  pgrep -f "ft_switch_pqv2.sh _go" > /dev/null && { echo "a go is already waiting"; exit 1; }
  nohup setsid bash "$C2/ops_g8/fresh/ft_switch_pqv2.sh" _go > /dev/null 2>&1 < /dev/null &
  echo "go issued: waiting for the next checkpoint of s3_ft1; log $F/switch_$TG.log";;

_go)
  SL=$F/switch_$TG.log; s() { echo "$(date -u +%FT%TZ) $*" | $U tee -a "$SL"; }
  # verify every edit before stopping anything
  [ -f "$H2" ] && (cd "$C2" && $U sha256sum --quiet -c <(head -n -1 "$H2")) > /dev/null 2>&1 || { s "code_pqv2 does not match $H2: no switch"; exit 1; }
  nd=$(diff <($U grep -v '^#' "$FL0") <($U grep -v '^#' "$FL2") | grep -c '^[<>]'); [ "$nd" = "$NDIFF" ] || { s "flags_pqv2.env changed ($nd diff lines vs flags_df.env, expected $NDIFF): no switch"; exit 1; }
  [ -f "$CFG2" ] && $U grep -q "$(cut -d' ' -f3 $P/data_choice.txt | cut -d= -f2)" "$CFG2" || { s "cfg $CFG2 missing or not the prepared data: no switch"; exit 1; }
  grep -q "ACP_POOL_QV2=1" "$FL2" || { s "flags_pqv2.env lacks the switches: no switch"; exit 1; }
  last=$(ls "$R"/ckpt_*.pt | sort | tail -1); s "go: code/flags verified; newest checkpoint $(basename "$last"); waiting for the next one (every 250 iterations, ~35 min)"
  s "fallback: touch $R/STOP; cp $R/ckpt_<N>.pt $R/latest.pt; mv $R/pool_archive $R/pool_archive_pqv2; cp -al $R/pool_archive_pre_pqv2 $R/pool_archive; rm $R/STOP; MODE=finetune BASE=ft1 FT_CODE=$C0 FT_FLAGS=$FL0 FT_DATA=$CFG0 FT_HASH=$F/code_hash_df.txt bash $C0/ops_g8/fresh_run.sh start"
  for _ in $(seq 1 180); do
    new=$(ls "$R"/ckpt_*.pt | sort | tail -1)
    if [ "$new" != "$last" ]; then
      a=$(stat -c %s "$new"); sleep 20; b=$(stat -c %s "$new")
      [ "$a" = "$b" ] && break
    fi
    systemctl is-active --quiet acp-s3_ft1 || { s "acp-s3_ft1 stopped while waiting: no switch"; exit 1; }
    sleep 20
  done
  [ "$new" != "$last" ] || { s "no new checkpoint in 60 min: no switch"; exit 1; }
  N=$(basename "$new" .pt); N=$((10#${N#ckpt_})); s "checkpoint $N written; stopping acp-s3_ft1 (STOP file)"
  $U touch "$R/STOP"
  for _ in $(seq 1 30); do systemctl is-active --quiet acp-s3_ft1 || break; sleep 10; done
  systemctl is-active --quiet acp-s3_ft1 && { s "unit still active after 5 min: sudo systemctl stop acp-s3_ft1"; sudo systemctl stop acp-s3_ft1; sleep 15; }
  for _ in $(seq 1 12); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 10; done
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { s "GPU still busy after the stop: NOT starting pqv2 (check by hand)"; exit 1; }
  [ -f "$R/latest.pt" ] && $U cp -p "$R/latest.pt" "$R/latest_pre_pqv2.pt"
  $U cp -p "$new" "$R/latest.pt.tmp" && $U mv "$R/latest.pt.tmp" "$R/latest.pt"
  $U mkdir -p "$R/walks"
  # the archive as code_df left it, hard-linked (instant; saves replace files, so these stay the pre-switch archive for the fallback)
  $U rm -rf "$R/pool_archive_pre_pqv2"; $U cp -al "$R/pool_archive" "$R/pool_archive_pre_pqv2" && s "archive kept as pool_archive_pre_pqv2 (hard links)"
  $U rm -f "$R/STOP"
  echo "$TG restart at $N: code_$TG ($(tail -1 $H2 | cut -c1-30)), $FL2, $CFG2; fallback ckpt_$(printf %06d $N).pt + latest_pre_pqv2.pt with code_df / flags_df.env" | $U tee -a "$R/supervisor.log" > /dev/null
  s "stopped at $N; latest.pt = ckpt_$(printf %06d $N).pt (old latest kept as latest_pre_pqv2.pt); starting pqv2"
  bash "$0" _start >> /dev/null 2>&1 || { s "pqv2 start FAILED (see $F/chain.log)"; exit 1; }
  s "pqv2 started: $(systemctl is-active acp-s3_ft1)";;

startnow)  # the fine-tune is already stopped (coordinator unit acp-ft1-stop29500, user 2026-12-01): verify, keep the fallback, start now
  SL=$F/switch_$TG.log; s() { echo "$(date -u +%FT%TZ) $*" | $U tee -a "$SL"; }
  [ -f "$F/$MK" ] || { s "not prepared ($F/$MK missing): no start"; exit 1; }
  (cd "$C2" && $U sha256sum --quiet -c <(head -n -1 "$H2")) > /dev/null 2>&1 || { s "code_pqv2 does not match $H2: no start"; exit 1; }
  nd=$(diff <($U grep -v '^#' "$FL0") <($U grep -v '^#' "$FL2") | grep -c '^[<>]'); [ "$nd" = "$NDIFF" ] || { s "flags_pqv2.env: $nd diff lines vs flags_df.env, expected $NDIFF: no start"; exit 1; }
  systemctl is-active --quiet acp-s3_ft1 && { s "acp-s3_ft1 is still running: no start"; exit 1; }
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { s "a GPU is busy: no start"; exit 1; }
  N=${START_CKPT:-29500}; CK=$R/ckpt_$(printf %06d $N).pt
  [ -f "$CK" ] || { s "$CK missing: no start"; exit 1; }
  cmp -s "$CK" "$R/latest.pt" || { [ -f "$R/latest.pt" ] && $U cp -p "$R/latest.pt" "$R/latest_pre_pqv2.pt"; $U cp -p "$CK" "$R/latest.pt.tmp" && $U mv "$R/latest.pt.tmp" "$R/latest.pt"; }
  $U mkdir -p "$R/walks"
  $U rm -rf "$R/pool_archive_pre_pqv2"; $U cp -al "$R/pool_archive" "$R/pool_archive_pre_pqv2" && s "archive kept as pool_archive_pre_pqv2 (hard links)"
  s "fallback: touch $R/STOP; cp $CK $R/latest.pt; mv $R/pool_archive $R/pool_archive_pqv2; cp -al $R/pool_archive_pre_pqv2 $R/pool_archive; rm $R/STOP; MODE=finetune BASE=ft1 FT_CODE=$C0 FT_FLAGS=$FL0 FT_DATA=$CFG0 FT_HASH=$F/code_hash_df.txt bash $C0/ops_g8/fresh_run.sh start"
  $U rm -f "$R/STOP"
  echo "$TG start at $N: code_$TG ($(tail -1 $H2 | cut -c1-30)), $FL2, $CFG2; fallback $CK with code_df / flags_df.env" | $U tee -a "$R/supervisor.log" > /dev/null
  s "latest.pt = ckpt_$(printf %06d $N).pt; STOP removed; starting pqv2"
  bash "$0" _start >> /dev/null 2>&1 || { s "pqv2 start FAILED (see $F/chain.log)"; exit 1; }
  s "pqv2 started: $(systemctl is-active acp-s3_ft1)";;

_start)
  MODE=finetune BASE=ft1 FT_CODE=$C2 FT_FLAGS=$FL2 FT_DATA=$CFG2 FT_HASH=$H2 bash "$C2/ops_g8/fresh_run.sh" start;;

status)
  ls "$F/$MK" "$P/$FK" 2>/dev/null; tail -5 "$L" 2>/dev/null | cut -c1-300; tail -5 "$F/switch_$TG.log" 2>/dev/null
  systemctl is-active acp-s3_ft1; grep "pqv2 restart" "$R/supervisor.log" 2>/dev/null | tail -1;;
*) sed -n 2,20p "$0";;
esac
