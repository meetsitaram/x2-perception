#!/bin/bash
# smpf r10 watcher (2026-12-02), tmux smpf_r10w, "r10w:" lines in progress.log. Judges r10 (entropy 0.003 + std ceiling at the start
# weights) per 500-iteration window on its own segment (seg_report.py + r10_extra.py) against r9's window 34,500-35,000, same tools:
# success 0.5122, mean fall (7 families) 0.3866, in-place 0.0631, stall 0.0022, toe on face 0.1489, stairs down/up unsafe 0.2701/0.3664,
# strikes/crossing 0.2365, cross_step_p90 0.4479, giant share of 4x4 walks 0.1145, KEY instability 5.50 (r10_base_r9_34500_35000.json).
# Rollback (stop, r10 ckpts -> rb_r10/, restart from r10_start.pt with flags_smpf_r9.env) if over the windows judged:
#   success < base - 0.05 in two windows; mean fall > base + 0.05 in two or > base + 0.08 in one; in-place >= 2x base or stall >= 0.01 in one;
#   clean steps lost in two windows (toe on face > base + 0.03, or strikes/crossing > base + 0.05, or stairs down/up unsafe > base + 0.05).
# Also logs action_std mean/max vs the ceiling, KEY instability, cross_step_p90, giant share. 4 windows judged, then exit 0 (r10 kept).
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
log(){ echo "$(date -u +%FT%TZ) r10w: $*" >> $N/progress.log; }
waitck(){ c=$N/ckpt_$(printf %06d $1).pt; while [ ! -f $c ] || [ ! $c -nt $N/.r10_t0 ]; do sleep 120; done; sleep 300; }
mvlater(){ mkdir -p $N/$2; for c in $N/ckpt_*.pt; do i=$((10#$(basename $c .pt | sed "s/ckpt_//"))); [ $i -gt $1 ] && mv $c $N/$2/; done; true; }
stop_train(){ PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
  [ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
  kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
  tmux kill-session -t smpf_train 2>/dev/null || true; }
start_train(){ cp $1 $N/latest.pt; cp $2 $N/flags_smpf.env; rm -f $N/DONE $N/FAILED; tmux new-session -d -s smpf_train "bash $N/run.sh"
  sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
  tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"; }
J(){ python3 -c "import json,sys; d=json.load(open('$1')); print(eval(sys.argv[1]))" "$2"; }
P(){ python3 -c "print(int($1))"; }
# start iteration and the std ceiling from the startup lines
while ! grep -q "^\[resume\]" <(tail -n +$(cat $N/.r10_line0) $N/train.out); do sleep 30; done
S0=$(tail -n +$(cat $N/.r10_line0) $N/train.out | grep -m1 "^\[resume\]" | sed 's/.*at iteration \([0-9]*\).*/\1/')
CEIL=$(tail -n +$(cat $N/.r10_line0) $N/train.out | grep -m1 "anchor (start weights): std" | sed 's/.*std //')
log "start iteration $S0, std ceiling (mean of per-joint caps) ${CEIL:-NOT FOUND}"
[ -z "$CEIL" ] && CEIL=9
E=$(( (S0 + 249) / 250 * 250 + 500 )); nS=0; nF=0; nC=0
for k in 1 2 3 4; do
  waitck $E; A=$((E - 500))
  python3 $N/seg_report.py $N $E $A > $N/r10_win_$E.json; python3 $N/r10_extra.py $N $A $E > $N/r10_extra_$E.json
  W=$N/r10_win_$E.json; X=$N/r10_extra_$E.json
  SU=$(J $W "d.get('success', 0)"); FA=$(J $W "round(sum(d['clean'][k]['fall'] for k in d['clean'] if k.startswith('fam_'))/7, 4)")
  INP=$(J $W "d['clean'].get('inplace_rate', 0)"); STL=$(J $W "d['clean'].get('stall_rate', 0)"); TOE=$(J $W "d.get('toe_on_face', 0)")
  SDU=$(J $W "d.get('stairs_down_unsafe', 0)"); SUU=$(J $W "d.get('stairs_up_unsafe', 0)")
  STK=$(J $X "d['strikes_per_crossing'] or 0"); SM=$(J $X "d['action_std_mean']"); SX=$(J $X "d['action_std_max'] or 0")
  log "window $A-$E: $(cut -c1-700 $W)"
  log "window $A-$E extra: $(cat $X)"
  nS=$((nS + $(P "$SU < 0.4622"))); nF=$((nF + $(P "$FA > 0.4366")))
  nC=$((nC + $(P "$TOE > 0.1789 or $STK > 0.2865 or $SDU > 0.3201 or $SUU > 0.4164")))
  HARD=$(P "$FA > 0.4666 or $INP >= 0.1262 or $STL >= 0.01")
  log "window $E: success $SU (r9 0.512), fall $FA (0.387), in-place $INP (0.063), stall $STL (0.002), toe $TOE (0.149), strikes/cross $STK (0.237), down/up unsafe $SDU/$SUU (0.270/0.366), std mean/max $SM/$SX (ceiling $CEIL); counts success $nS fall $nF clean $nC hard $HARD"
  [ "$(P "$SX > $CEIL + 0.002")" = 1 ] && log "WARNING action_std max $SX above the ceiling $CEIL"
  if [ $nS -ge 2 ] || [ $nF -ge 2 ] || [ $nC -ge 2 ] || [ "$HARD" = 1 ]; then
    stop_train; mvlater $S0 rb_r10; start_train $N/r10_start.pt $N/flags_smpf_r9.env
    log "ROLLBACK r10 at $E -> r10_start.pt (iteration $S0) with flags_smpf_r9.env (r9 limits); r10 ckpts in rb_r10/"; exit 4
  fi
  E=$((E + 500))
done
log "r10 kept after 4 windows (to $((E - 500))); watcher exits"
exit 0
