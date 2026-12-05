#!/usr/bin/env bash
# s3_ft1 restart "r2" (approved by the user 2026-12-01; switched only on the user's go, relayed by the coordinator). Four changes:
#   1. ACP_FT_LR_MAX 1.25e-5 -> 2.5e-5 (flags only; the LR sat at the cap from 23,000 with ppo/kl ~0.001 vs ACP_FT_KL 0.004). Every
#      other gentle setting stays; FT_IT0 23000 (ramp done, FT_R = 1) and the anchor on the release init_ckpt_023000.pt.
#   2. wall-station goal routes (final station 0.25-0.35 m from a tall wall / post, ~5 % of goal draws; tools/wall_stations.py)
#   3. ext_beam_pile back among the goal families (user: "i like the beam pile"); stepping stones, loose debris, gauntlet stay out
#   4. crash fixes: planner Recorder slot overflow at odd MAXT (11:35 crash), atomic / self-healing label cache (05:39 crash)
#   switches at prepare: WALL_STATIONS=0 (no wall-station routes), SEEN_FOOTMAX=0 (no change 5); the LR cap may already be live (LR-only
#   restart of 2026-12-01 at 27,000), then flags_r2 keeps it
#   0. (top item) data v5w: re-import with the riser tilt fix (tools/solid_prims.py MAX_TILT; phantom slabs at button 3)
#   5. ACP_SEEN_FOOTMAX=1 (own switch, on by default; SEEN_FOOTMAX=0 at prepare leaves it out): seen height = max over the 10 cm map cell
# The running unit, its code_frozen, flags.env and cfg are never modified: r2 has its own code dir (code_r2), flags (flags_r2.env),
# cfg (cfg/ft_s3_r2.json) and data (v5w rasters, data/goals/goal_tiles_v5w_ft.json); fresh_run.sh reads them from FT_CODE / FT_FLAGS / FT_DATA.
#
#   CODE_FROM=<staged code with config/> bash ft_switch_r2.sh prepare   CPU only: code_r2, flags_r2, data + cfg, gates, tests, data check,
#                                                                       2-rank CPU training smoke -> $F/$MK (log $P/prepare_r2.log)
#   bash $F/code_r2/ops_g8/fresh/ft_switch_r2.sh go     detached: waits for the next checkpoint, stops acp-s3_ft1 (STOP file), makes
#                                                       that checkpoint latest.pt, starts acp-s3_ft1 with r2 (log $F/switch_$TG.log)
#   bash ... status
set -u
T=${T:-/mnt/filesystem-g4/tracks/acp}; F=$T/runs/finetune_ft1; R=$T/runs/s3_ft1; P=$T/runs/ft1_r2_prep
U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
PY=${PY:-/opt/acp_home/acp_env/bin/python}
# PKG=datafix (user 2026-12-01 "fix them", top priority): only the riser data fix (data v5y = the v5u families re-imported with the fixed
# solid_prims.raster_risers; v5x had the first, box-hungry version of the fix: 1146 walls on one tile) + the crash fixes, on top of the live LR cap; no beam pile, no wall stations, no ACP_SEEN_FOOTMAX.
# PKG=full (default): everything (data v5w + beam pile + wall stations + ACP_SEEN_FOOTMAX). Each package has its own dirs and markers.
PKG=${PKG:-full}
if [ "$PKG" = datafix ]; then
  TG=df; DTAG=v5z; DSKIP=ext_stepping_stones,ext_beam_pile,ext_loose_debris,ext_gauntlet; SEEN_FOOTMAX=${SEEN_FOOTMAX:-0}; WALL_STATIONS=0
else
  TG=r2; DTAG=v5w; DSKIP=ext_stepping_stones,ext_loose_debris,ext_gauntlet
fi
C2=$F/code_$TG; FL2=$F/flags_$TG.env; CFG2=$F/cfg/ft_s3_$TG.json; GT2=$T/data/goals/goal_tiles_${DTAG}_ft.json; H2=$F/code_hash_$TG.txt
MK=$(echo $TG | tr a-z A-Z)_PREPARED; FK=$(echo $TG | tr a-z A-Z)_FAILED
LR_OLD=1.25e-5; LR_NEW=${LR_NEW:-2.5e-5}
L=$P/prepare_$TG.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
die() { say "FAILED: $*"; echo "$*" > "$P/$FK"; exit 1; }
inr2() {  # run a command as the track user with the r2 flags, in code_r2, CPU only, no override switches
  $U bash -c "set -a; . <(grep -v '^#' $FL2); set +a; unset ACP_ALLOW_SEEN_MISMATCH ACP_ALLOW_HFIELD ACP_REALISM_OVERRIDE; export CUDA_VISIBLE_DEVICES= PYTHONPATH=${ACP_TOOLS_DIR:-/mnt/filesystem-g4/tools}:$C2 ACP_DEPLOY_NODE=$C2/deploy_ref/node.py OMP_NUM_THREADS=8; cd $C2 && nice -n 19 taskset -c 64-95 $*"
}

case "${1:-}" in
prepare)
  SRC=${CODE_FROM:?CODE_FROM=<staged code folder with acp/, ops/, ops_g8/, tools/, supervise.sh, config/>}
  [ -f "$SRC/config/sim_realism.py" ] || { echo "CODE_FROM has no config/sim_realism.py"; exit 2; }
  $U mkdir -p "$P"; $U chmod 777 "$P"; rm -f "$P/$FK"; $U rm -f "$F/$MK"; : >> "$L"
  # 1. code_r2 (frozen copy, same layout as code_frozen); the running code_frozen is not touched
  [ -d "$C2" ] && [ "${REFREEZE:-0}" != 1 ] && die "$C2 exists (REFREEZE=1 to replace it before the switch)"
  $U rsync -a --delete --exclude='gear_sonic/data' --exclude='cfg' --exclude='__pycache__' --exclude='scratch' --exclude='*.pt' --exclude='data_build' --exclude='staged' "$SRC/" "$C2/"
  [ -e "$C2/gear_sonic/data" ] || $U ln -s "$T/code/gear_sonic/data" "$C2/gear_sonic/data"
  [ -e "$C2/cfg" ] || $U ln -s "$T/code/cfg" "$C2/cfg"
  $U bash -c "cd $C2 && find . -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > $H2 && echo \"combined \$(cut -d' ' -f1 $H2 | sha256sum | cut -c1-16)  source $SRC (r2)\" >> $H2"
  say "code_r2 frozen: $(tail -1 $H2)"
  # 2. flags_r2.env = flags.env with the LR cap changed and nothing else (checked)
  # the LR-only restart of 2026-12-01 (~13:50 UTC, user: "increase that learning rate") may already have set flags.env to LR_NEW
  if $U grep -q "ACP_FT_LR_MAX=$LR_NEW " "$F/flags.env"; then LRD=0; else LRD=2; $U grep -q "ACP_FT_LR_MAX=$LR_OLD " "$F/flags.env" || die "flags.env has neither LR cap"; fi
  { echo "# r2 restart (2026-12-01, ops_g8/fresh/ft_switch_r2.sh): flags.env of s3_ft1 with ACP_FT_LR_MAX $LR_OLD -> $LR_NEW (user-approved); nothing else changed"
    $U sed "s/ACP_FT_LR_MAX=$LR_OLD /ACP_FT_LR_MAX=$LR_NEW /" "$F/flags.env"
    # 5th change (coordinator 2026-12-01, its own switch; SEEN_FOOTMAX=0 at prepare drops it): seen height = max over the 10 cm map cell
    # (thin obstacles no longer flicker in the planner map / tracker scan; gear_sonic/supermimic/terrain.py SEEN_GROW, acp/route_seen.py)
    [ "${SEEN_FOOTMAX:-1}" = 1 ] && { echo "# seen height = max over the map cell footprint (2026-12-01; docs/FINDINGS.md 'How the fine-tune fails at apparatus button 3')"; echo "ACP_SEEN_FOOTMAX=1"; }
  } | $U tee "$FL2" > /dev/null
  nd=$(diff <($U cat "$F/flags.env" | grep -v '^#') <($U cat "$FL2" | grep -v '^#') | grep -c '^[<>]')
  [ "$nd" = $((LRD + ${SEEN_FOOTMAX:-1})) ] || die "flags_r2.env differs from flags.env in more than the LR line (+ ACP_SEEN_FOOTMAX) ($nd lines)"
  $U grep -q "ACP_FT_IT0=23000 " "$FL2" && $U grep -q "ACP_FT_ANCHOR_CKPT=$F/init_ckpt_023000.pt" "$FL2" || die "FT_IT0 / anchor not as the running run"
  say "flags_r2.env: ACP_FT_LR_MAX $LR_OLD -> $LR_NEW, ACP_SEEN_FOOTMAX=${SEEN_FOOTMAX:-1}, nothing else; FT_IT0 23000, anchor init_ckpt_023000.pt"
  # 3. data v5w: the v5u import with the fixed tools/solid_prims.py (riser tilt <= 30 deg: no phantom slabs; coordinator / user
  #    2026-12-01 "lets fix the training first") and ext_beam_pile kept; new files only (import_v5w.sh), then the r2 goal tiles
  GW=$T/data/goals/goal_tiles_$DTAG.json; HW=$T/data/clips/hmap_ext_${DTAG}_40mm.npz; HWP=$T/data/clips/hmap_ext_${DTAG}_phys_40mm.npz
  if [ ! -f "$GW" ]; then
    say "importing $DTAG (CPU)"; TAG=$DTAG SKIP=$DSKIP FIX=$C2/tools/solid_prims.py bash "$C2/ops_g8/fresh/import_v5w.sh" || die "$DTAG import (see $P/import_$DTAG.log)"
    [ -f "$P/IMPORT_$DTAG.DONE" ] || die "$DTAG import: $(cat $P/IMPORT_$DTAG.FAILED 2>/dev/null)"
  fi
  say "$DTAG: $(cat $P/import_$DTAG.time 2>/dev/null); $(grep 'solid-shape audit' $P/import_$DTAG.log | tail -1 | cut -c1-300)"
  inr2 "$PY tools/riser_diff.py $T/data/goals/goal_tiles_v5u.json $GW" > "$P/riser_diff_$DTAG.json" 2>> "$L" || die "riser_diff"
  say "riser boxes changed: $(tail -1 $P/riser_diff_$DTAG.json)"
  WSL=$($PY -c "import json; print(json.load(open('$P/track_$DTAG/data/cfg/stage3${DTAG}_sets.json'))['wall_slots'])")
  if [ "$PKG" = datafix ]; then GT2=$GW
  elif [ ! -f "$GT2" ] || [ "${KEEP_GT:-0}" != 1 ]; then
    # WALL_STATIONS=0 (switchable: the user is checking the official apparatus CAD; the premise may change): beam pile only
    inr2 "env WST_SHARE=$([ "${WALL_STATIONS:-1}" = 1 ] && echo 0.05 || echo 0) WST_WALL_SLOTS=$WSL $PY tools/wall_stations.py --base $GW --split-beam --hmap $HW --phys $HWP --out $GT2" >> "$L" 2>&1 || die "wall_stations.py"
  fi
  WALL_STATIONS_ON=$([ "$PKG" != datafix ] && [ "${WALL_STATIONS:-1}" = 1 ] && echo 1 || echo 0)
  [ "$PKG" = datafix ] || say "goal tiles $GT2: $($PY -c "import json; r=json.load(open('$GT2.report.json')); print({k: r.get(k) for k in ('beam_pile_routes', 'wall_station_routes', 'expected_share_of_drawn_goal_routes', 'leaving_by_turn', 'heading_err_max_rad', 'refused_by_solid_audit', 'tiles_total')})")"
  $U "$PY" "$C2/tools/ft_r2_make_cfg.py" "$F/cfg/ft_s3_mix_rs.json" "$CFG2" "$GT2" "$WSL" "$DTAG" || die "cfg"
  say "cfg $CFG2 (= ft_s3_mix_rs.json with rasters v5w, goal tiles v5w_ft, wall_slots $WSL)"
  # 4. realism gate (solid audit, solid objects, seen_phys, sim_realism contact / strike), no override
  inr2 "$PY -m acp.realism_gate --data $CFG2 --run $P" >> "$L" 2>&1 || die "REALISM GATE REFUSED $CFG2 (see $L)"
  say "realism gate passed: $(grep sim_realism_summary $P/launch_flags.txt | tail -1 | cut -c1-400)"
  grep "^seen_phys\|^solid_objects" "$P/launch_flags.txt" | tail -2 | tee -a "$L"
  # 5. tests (CPU), the fine-tune prepare set + the r2 tests
  for t in "-m acp.crash_fix_test" "tools/riser_fix_test.py" "-m acp.seen_footmax_test" "-m acp.terrain_quat_test" "tools/wall_stations_test.py" "-m acp.ft_test" "-m acp.arm_terms_test" "-m acp.pad_routes_test" "-m acp.pad_sideback_test" \
           "-m acp.strike_release_test" "-m acp.next_terms_test" "-m acp.realism_gate_test" "-m acp.dist_test"; do
    SB=""; [ "$t" = "-m acp.pad_routes_test" ] && SB="ACP_PAD_SIDEBACK=0"
    # acp.route_seen_test reads desktop data (~/acp_local_data): run on the desktop (passes there with ACP_SEEN_FOOTMAX off)
    inr2 "env $SB timeout 1800 $PY $t" >> "$L" 2>&1 && say "test $t ok" || die "test $t (see $L)"
  done
  # 6. data check: loads the r2 cfg as a rank does, writes the label cache the restart reuses
  inr2 "env EXPECT_BEAM=$([ "$PKG" = datafix ] && echo 0 || echo 1) EXPECT_WST=$WALL_STATIONS_ON $PY tools/ft_r2_data_check.py $CFG2 $F/cfg/ft_s3_mix_rs.json $T/data/goals/goal_tiles_v5u.json" > "$P/data_check.json" 2>> "$L" || die "data check: $(tail -c 600 $P/data_check.json)"
  say "data check: $(tail -1 $P/data_check.json | cut -c1-900)"
  # 7. CPU training smoke: 2 gloo ranks x 8 envs, 3 iterations from the newest s3_ft1 checkpoint with code_r2 / flags_r2 / r2 cfg
  SM=$P/smoke; $U rm -rf "$SM"; $U mkdir -p "$SM"; CK=$(ls "$R"/ckpt_*.pt | sort | tail -1); IT=$(basename "$CK" .pt); IT=$((10#${IT#ckpt_}))
  $U cp -p "$CK" "$SM/init.pt"; END=$((IT + 3))
  $U bash -c "set -a; . <(grep -v '^#' $FL2); set +a; export CUDA_VISIBLE_DEVICES= ACP_DIST_BACKEND=gloo ACP_SMOKE_PREFILL=2000 OMP_NUM_THREADS=4 PYTHONPATH=${ACP_TOOLS_DIR:-/mnt/filesystem-g4/tools}:$C2 ACP_RANK_LOG_DIR=$SM \
    ACP_TRAIN_ARGS='--data $CFG2 --run $SM --device cpu --njmax 450 --heartbeat $SM/hb.json --ckpt-every 1 --resume --stage 3 --init $SM/init.pt --envs 16 --iters $END --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 100000 --rec-envs 16 --probe-envs 4 --gate-signal probe --ramp-gate 0'; \
    cd $C2 && timeout 5400 nice -n 19 taskset -c 64-95 $(dirname $PY)/torchrun --standalone --nproc_per_node 2 --no-python bash -c \
    'export ACP_DIST=1; if [ \"\$RANK\" -gt 0 ]; then exec \"\$0\" -m acp.train \$ACP_TRAIN_ARGS >> \"\$ACP_RANK_LOG_DIR/rank\$RANK.out\" 2>&1; fi; exec \"\$0\" -m acp.train \$ACP_TRAIN_ARGS' $PY >> $SM/train.out 2>&1" \
    || die "CPU training smoke (see $SM/train.out)"
  [ -f "$SM/ckpt_$(printf %06d $END).pt" ] || die "smoke wrote no ckpt_$(printf %06d $END).pt"
  grep -q "Traceback" "$SM/train.out" "$SM"/rank*.out 2>/dev/null && die "traceback in the smoke logs"
  grep -m6 "^\[ft\]\|^\[stage 3\]\|^\[recorder\]\|^\[data\] goal tiles\|route_seen_maps" "$SM/train.out" | cut -c1-300 | tee -a "$L"
  [ "$PKG" = datafix ] || grep -q "ext_beam_pile" "$SM/train.out" || die "smoke: ext_beam_pile not among the families"
  $U touch "$F/$MK"; say "$MK (go: PKG=$PKG bash $C2/ops_g8/fresh/ft_switch_r2.sh go)";;

go)  # detached; everything below runs in _go
  [ -f "$F/$MK" ] || { echo "not prepared ($F/$MK missing)"; exit 1; }
  systemctl is-active --quiet acp-s3_ft1 || { echo "acp-s3_ft1 is not running: nothing to switch (start r2 by hand: see _start)"; exit 1; }
  pgrep -f "ft_switch_r2.sh _go" > /dev/null && { echo "a go is already waiting"; exit 1; }
  PKG=$PKG nohup setsid bash "$C2/ops_g8/fresh/ft_switch_r2.sh" _go > /dev/null 2>&1 < /dev/null &
  echo "go issued: waiting for the next checkpoint of s3_ft1; log $F/switch_$TG.log";;

_go)
  SL=$F/switch_$TG.log; s() { echo "$(date -u +%FT%TZ) $*" | $U tee -a "$SL"; }
  last=$(ls "$R"/ckpt_*.pt | sort | tail -1); s "go: newest checkpoint $(basename "$last"); waiting for the next one (every 250 iterations, ~35 min)"
  for _ in $(seq 1 180); do                                    # at most 60 min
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
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { s "GPU still busy after the stop: NOT starting r2 (check by hand)"; exit 1; }
  # start exactly from checkpoint N (latest.pt may be newer by the time-based save): keep the old latest
  [ -f "$R/latest.pt" ] && $U cp -p "$R/latest.pt" "$R/latest_pre_r2.pt"
  $U cp -p "$new" "$R/latest.pt.tmp" && $U mv "$R/latest.pt.tmp" "$R/latest.pt"
  $U rm -f "$R/STOP"
  echo "$TG restart at $N (PKG=$PKG): code_$TG ($(tail -1 $H2 | cut -c1-30)), $FL2, $CFG2" | $U tee -a "$R/supervisor.log" > /dev/null
  s "stopped at $N; latest.pt = ckpt_$(printf %06d $N).pt (old latest kept as latest_pre_r2.pt); starting r2"
  PKG=$PKG bash "$0" _start >> /dev/null 2>&1 || { s "r2 start FAILED (see $F/chain.log)"; exit 1; }
  s "r2 started: $(systemctl is-active acp-s3_ft1)";;

_start)  # the original launcher (new copy in code_r2) with the r2 overrides; export / ftscore units keep running as they are
  MODE=finetune BASE=ft1 FT_CODE=$C2 FT_FLAGS=$FL2 FT_DATA=$CFG2 FT_HASH=$H2 bash "$C2/ops_g8/fresh_run.sh" start;;

status)
  ls "$F/$MK" "$P/$FK" 2>/dev/null; tail -5 "$L" 2>/dev/null | cut -c1-300; tail -5 "$F/switch_$TG.log" 2>/dev/null
  systemctl is-active acp-s3_ft1; grep -m1 "r2 restart" "$R/supervisor.log" 2>/dev/null;;
*) sed -n 2,20p "$0";;
esac
