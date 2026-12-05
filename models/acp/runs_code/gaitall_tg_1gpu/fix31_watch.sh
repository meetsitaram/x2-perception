#!/bin/bash
# gaitall_tg_1gpu copy (2026-12-03) of C fix31_watch.sh: run dir, tmux gaitall_tg_train, rollback fallback = the start checkpoint.
# fix31 watcher (2026-12-02), tmux fix31_watch, "f31w:" lines in progress.log. Per 500-iteration window of the current segment
# (fix31_window.py: seg_report + r10_extra + top-landing / up-tread / stair_land / stance-gap proxies) against the 31,000 policy on the
# same set-up (smpf r1 window 31,000-31,500, base_r1_31000_31500.json): success 0.492, fall 0.383, in-place 0.071, stall 0.0027,
# toe on face 0.205, strikes/crossing 0.323, stairs down unsafe 0.300, up heel 4.1 cm, up unsafe 0.374, instability 5.13.
# The first window (31,000-31,500: stair_land ramp, lambda settling) is logged, judged only by the HARD rule.
# ROLLBACK (from window 2) when:  success < base - 0.05 in two windows; fall > base + 0.05 in two or > base + 0.08 in one;
#   HARD in one window: in-place >= 2 x base or stall >= 0.01 (refusing = the reward-hacking signature);
#   clean steps lost in two windows: toe > base + 0.03, strikes/crossing > base + 0.05, stairs down unsafe > base + 0.05;
#   stairs-up fix failed in two windows: up heel mean < 0 (heel off the tread on average).
# WARN only (logged, not acted on): top_edge_share not lower than in window 2 by window 4; std max above the ceiling; instability > 1.3 x base.
# Rollback action (once): stop the train (TERM to its own PID), move later checkpoints to rb_fix31/, restart from the last checkpoint
# whose window passed (or 31,000) with flags_fix31_gentle.env (same fixes, the s3_ft1 gentle limits). A second rollback stops the run and
# writes STOPPED_BY_WATCHER (the GPU then idles until the track agent decides). 8 windows judged, then exit 0 (run continues to FIX_END).
N=${F31_RUN:-/mnt/filesystem-g4/tracks/acp/runs/gaitall_tg_1gpu}; BASE=${F31_BASE:-/mnt/filesystem-g4/tracks/acp/runs/gaitall_tg_1gpu/base_frozen_031000_runB_families.json}
DRY=${F31_DRY:-0}   # test mode: log the decision, stop / move / start nothing
TOOLS=/mnt/filesystem-g4/tracks/acp/runs/gaitall_tg_1gpu
# fix31r (2026-12-02): F31_FALLBACK = the one fallback flags file (ring run: flags_fix31_ring_gentle.env); F31_CLEAN_BASE=self = the
# clean-step bases (toe on face, strikes / crossing, stairs down unsafe) are this run's own first window: the padded ring touches faces
# 2 cm earlier, so those counts are not comparable with the true-ring 31,000 base (success / fall / in-place / stall stay vs that base).
FB=${F31_FALLBACK:-$N/flags_fix31_gentle.env}
log(){ echo "$(date -u +%FT%TZ) f31w: $*" >> $N/progress.log; }
waitck(){ c=$N/ckpt_$(printf %06d $1).pt; while [ ! -f $c ] || [ ! $c -nt $N/.f31w_t0 ]; do sleep 120; [ -f $N/FAILED ] && { log "run FAILED; watcher exits"; exit 3; }; done; sleep ${F31_SETTLE:-300}; }
J(){ python3 -c "import json,sys; d=json.load(open('$1')); v=eval(sys.argv[1]); print(v if v is not None else 'None')" "$2"; }
P(){ python3 -c "print(int(bool($1)))" 2>/dev/null || echo 0; }
stop_train(){ PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
  [ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
  kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
  tmux kill-session -t gaitall_tg_train 2>/dev/null || true; }
mvlater(){ mkdir -p $N/$2; for c in $N/ckpt_*.pt; do i=$((10#$(basename $c .pt | sed "s/ckpt_//"))); [ $i -gt $1 ] && mv $c $N/$2/; done; true; }
touch $N/.f31w_t0; [ -f $N/.f31w_rb ] && RB=1 || RB=0
B_SU=$(J $BASE "d['success']"); B_FA=$(J $BASE "d['fall']"); B_IN=$(J $BASE "d['inplace']"); B_TO=$(J $BASE "d['toe_on_face']")
B_ST=$(J $BASE "d['strikes_per_cross']"); B_SD=$(J $BASE "d['stairs_down_unsafe']"); B_IS=$(J $BASE "d['instability']")
while ! [ -f $N/train.out ] || ! grep -q "^\[resume\]" <(tail -n +${L0:-1} $N/train.out); do sleep 30; done
S0=$(grep "^\[resume\]" $N/train.out | tail -1 | sed 's/.*at iteration \([0-9]*\).*/\1/')
CEIL=$(grep "anchor (start weights): std" $N/train.out | tail -1 | sed 's/.*std //')
log "start iteration $S0, std ceiling log line ${CEIL:-NOT FOUND} (x ACP_FT_STD_MULT applied after it), rollback done before: $RB"
GOOD=$S0; E=$(( (S0 + 499) / 500 * 500 )); [ $E -le $S0 ] && E=$((S0 + 500)); nS=0; nF=0; nC=0; nU=0; TE2=""
for k in 1 2 3 4 5 6 7 8; do
  waitck $E; A=$((E - 500)); W=$N/f31w_win_$E.json
  python3 $TOOLS/fix31_window.py $N $A $E > $W 2>/dev/null
  log "window $A-$E: $(cut -c1-900 $W)"
  SU=$(J $W "d['success']"); FA=$(J $W "d['fall']"); IN=$(J $W "d['inplace']"); STL=$(J $W "d['stall']"); TO=$(J $W "d['toe_on_face']")
  STK=$(J $W "d['strikes_per_cross']"); SD=$(J $W "d['stairs_down_unsafe']"); UH=$(J $W "d['up_heel_mean']"); TE=$(J $W "d.get('top_edge_share')")
  SX=$(J $W "d['std_max']"); IS=$(J $W "d['instability']")
  LV=$(J $W "d.get('level_mean')"); LF=$(J $W "d.get('level_fam')"); LG=$(P "0") ; LG=$(python3 -c "print('None' if '$LV' == 'None' or '${LVP:-None}' == 'None' else round($LV - ${LVP:-0}, 3))")
  [ "${LVP:-None}" = None ] && LG=$(J $W "None if d.get('level_mean') is None or d.get('level_mean_start') is None else round(d['level_mean'] - d['level_mean_start'], 3)")
  # plateau (user stop rule, coordinator 2026-12-03): a window counts only when success is not +1 pt over the best AND the mean curriculum
  # level rose less than +0.1 in that window; logged (PLATEAU_3 marker at three in a row), never acted on here
  if [ "$(P "$SU != None and $SU >= ${BEST:-0} + 0.01")" = 1 ]; then BEST=$SU; nP=0
  elif [ "$(P "$LG != None and $LG < 0.1")" = 1 ]; then nP=$((${nP:-0} + 1)); else nP=0; fi
  log "window $E curriculum: level mean $LV (gain $LG) per family $LF; best success ${BEST:-None}; plateau count ${nP:-0} of 3 (flat success AND level gain < +0.1)"
  [ "${nP:-0}" -ge 3 ] && { touch $N/PLATEAU_3; log "PLATEAU_3: three windows without +1 pt success and without +0.1 level (stop rule met; track agent decides)"; }
  LVP=$LV
  log "window $E learning (stage-3 adaptive): lr first $(J $W "d.get('lr_first')") mean $(J $W "d.get('lr_mean')") last $(J $W "d.get('lr_last')") kl mean $(J $W "d.get('kl_mean')") action std $(J $W "d.get('std_last')") (s3_v2 range: lr 5e-5..7.6e-5, kl 0.012-0.015, std ~0.22)"
  log "window $E per family [success, level]: $(python3 -c "import json; d=json.load(open('$W')); s=d.get('succ_fam') or {}; l=d.get('level_fam') or {}; print('; '.join('%s %s %s' % (f, s.get(f), l.get(f)) for f in sorted(set(s) | set(l))))")"
  HARD=$(P "$IN != None and $IN >= 2 * $B_IN or $STL != None and $STL >= 0.01 or $FA != None and $FA > $B_FA + 0.08")
  if [ "${F31_BASE_SELF:-0}" = 1 ] && [ $k = 1 ]; then      # gaitall: B's base is from 7 families; C's own first window is its base
    for v_ in "B_SU:$SU" "B_FA:$FA" "B_IN:$IN" "B_IS:$IS" "B_TO:$TO" "B_ST:$STK" "B_SD:$SD"; do [ "${v_#*:}" != None ] && eval "${v_%%:*}=${v_#*:}"; done
    HARD=$(P "$STL != None and $STL >= 0.01")
    log "bases set from this run's first window (F31_BASE_SELF, 20 families): success $B_SU fall $B_FA in-place $B_IN instability $B_IS toe $B_TO strikes/cross $B_ST down unsafe $B_SD"
  fi
  if [ "${F31_CLEAN_BASE:-}" = self ] && [ $k = 1 ]; then
    [ "$TO" != None ] && B_TO=$TO; [ "$STK" != None ] && B_ST=$STK; [ "$SD" != None ] && B_SD=$SD
    log "clean-step bases set from this run's first window (padded ring): toe $B_TO strikes/cross $B_ST down unsafe $B_SD"
  fi
  if [ $k -ge 2 ] || [ $A -gt $S0 ]; then
    nS=$((nS + $(P "$SU != None and $SU < $B_SU - 0.05 and not ($LG != None and $LG >= 0.1)"))); nF=$((nF + $(P "$FA != None and $FA > $B_FA + 0.05")))
    nC=$((nC + $(P "($TO != None and $TO > $B_TO + 0.03) or ($STK != None and $STK > $B_ST + 0.05) or ($SD != None and $SD > $B_SD + 0.05)")))
    nU=$((nU + $(P "$UH != None and $UH < 0")))
    [ -z "$TE2" ] && TE2=$TE
  fi
  log "window $E: success $SU (base $B_SU) fall $FA ($B_FA) in-place $IN ($B_IN) stall $STL toe $TO ($B_TO) strikes/cross $STK ($B_ST) down unsafe $SD ($B_SD) up heel $UH (0.041) top edge share $TE std max $SX instability $IS ($B_IS); counts success $nS fall $nF clean $nC up $nU hard $HARD"
  [ "$(P "$IS != None and $IS > 1.3 * $B_IS")" = 1 ] && log "WARN instability $IS > 1.3 x base $B_IS"
  log "window $E overlift (true sole, metrics_v2): share all graded $(J $W "d.get('ol_share')") crossings $(J $W "d.get('ol_share_cross')") excess $(J $W "d.get('ol_excess')") cost/swing $(J $W "d.get('ol_cost_per_swing')") per family $(J $W "d.get('ol_fam')") (eval baseline 31,000: 12 %; early gate 31,500 eval <= 15 %)"
  log "window $E gait (level ground, training): stride p50 $(J $W "d.get('stride_p50')") p90 $(J $W "d.get('stride_p90')") >1m share $(J $W "d.get('stride_over_1m')") mean $(J $W "d.get('flat_stride')") m cadence $(J $W "d.get('flat_cadence')") /s short share $(J $W "d.get('short_share')") arm dev $(J $W "d.get('arm_dev')") rad; raw gait_stride $(J $W "d.get('gait_stride_raw')") arm_swing $(J $W "d.get('arm_swing_raw')") arm_style $(J $W "d.get('arm_style_raw')") arm_pose $(J $W "d.get('arm_pose_raw')"); std arm $(J $W "d.get('std_arm')") leg $(J $W "d.get('std_leg')")"
  [ $E = 31500 ] && log "EARLY GATES 31,500 (report only; training proxies, the eval decides): flat stride $(J $W "d.get('flat_stride')") (>= 0.28) cadence $(J $W "d.get('flat_cadence')") (<= 3) overlift share $(J $W "d.get('ol_share')") (<= 0.15); arm swing >= 0.15 rad and routes come from the desktop eval (eval-gaitall-watch) of pair_gaitall_1gpu_031500"
  LB=$(J $W "d.get('liftbin')"); log "window $E lift-off bins [n, strike/graze/trip share]: $LB; step-overs paid $(J $W "d.get('stepover_paid')") of clean $(J $W "d.get('stepover_clean')")"
  [ "$(P "($(J $W "(d.get('liftbin') or {}).get('2_4', [0, 0])[1]") > 0.30)")" = 1 ] && log "WARN strike share at 2-4 cm lift-off > 0.30 (closer stances raising strikes; earlier data 55 % at 0-2 cm, 15 % at 4-7 cm)"
  [ $k -ge 4 ] && [ -n "$TE2" ] && [ "$(P "$TE != None and $TE2 != None and $TE >= $TE2")" = 1 ] && log "WARN top-edge share $TE not below window-2 value $TE2 (Fix A not biting)"
  if [ $nS -ge 2 ] || [ $nF -ge 2 ] || [ $nC -ge 2 ] || [ $nU -ge 2 ] || [ "$HARD" = 1 ]; then
    [ $DRY = 1 ] && { log "DRY: would roll back at $E to iteration $GOOD (rollback before: $RB)"; exit 9; }
    stop_train; mvlater $GOOD rb_fix31_$E
    if [ $RB = 1 ]; then touch $N/STOPPED_BY_WATCHER; log "SECOND ROLLBACK at $E: run stopped (STOPPED_BY_WATCHER), checkpoints after $GOOD in rb_fix31_$E/; track agent decides"; exit 5; fi
    touch $N/.f31w_rb; GC=$N/ckpt_$(printf %06d $GOOD).pt; [ -f $GC ] || GC=$N/ckpt_$(printf %06d $(cat $N/START_IT)).pt
    true   # tg: rollback start = ckpt_<START_IT>.pt in this folder (copy of C newest checkpoint)
    cp $GC $N/latest.pt; rm -f $N/DONE $N/FAILED
    tmux new-session -d -s gaitall_tg_train "HOME=$HOME FLAGS=$FB bash $N/run.sh"
    log "ROLLBACK at $E -> $(basename $GC) (iteration $GOOD) with $(basename $FB); later ckpts in rb_fix31_$E/; watcher restarts itself"
    L0=$(( $(wc -l < $N/train.out) + 1 )) exec bash $0
  fi
  GOOD=$E; E=$((E + 500))
done
log "8 windows judged (to $((E - 500))); watcher exits, run continues"
exit 0
