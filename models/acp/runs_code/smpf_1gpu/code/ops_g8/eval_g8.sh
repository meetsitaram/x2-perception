#!/usr/bin/env bash
# Eval scheduler on the 8-GPU node (2026-11-30, 4x4 population): every 10 min, score (ops_g8/score_g8.sh, CPUs 64-95,160-191 in
# acp-aux.slice, at most 2 pairs at once = about 48 processes) the newest exported pair of (a) the best eligible run in
# runs/pbt_status.txt and (b) the fixed reference run s3_v6z4 at multiples of 1,000; plus the baselines once (s3_v6f 34,500 and the
# robot's release s3_v2 23,000). Scorecards: eval_g8/<run>_<it>/scorecard.md, collected into eval_g8/scorecards.md.
#   sudo systemd-run --unit acp-evalsched --collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 bash .../ops_g8/eval_g8.sh
set -u
T=/mnt/filesystem-g4/tracks/acp; E=$T/eval_g8; OPS=$T/ops_g8
U="setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
start() {   # pair_dir out_name label
  local o=$E/$2; [ -f $o/SCORED ] || [ -f $o/QUEUED ] && return 0
  [ $(systemctl list-units "acp-score-*" --no-legend --state=active | wc -l) -ge 2 ] && return 1
  $U mkdir -p $o; $U touch $o/QUEUED
  systemd-run --unit acp-score-$2 --collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 -p WorkingDirectory=/tmp \
    $U bash $OPS/score_g8.sh "$1" "$o" "$3" > /dev/null 2>&1
}
newest() {  # run [mod]: newest DONE pair iteration (multiple of mod)
  ls -d $T/eval/pair_$1_* 2>/dev/null | sort | while read d; do it=${d##*_}; [ -f $d/DONE ] && [ $((10#$it % ${2:-500})) -eq 0 ] && echo $it; done | tail -1
}
while true; do
  start $T/eval/pair_s3_v6f_034500 s3_v6f_034500 "s3_v6f 34,500 (start point of every variant)"
  start $T/evalkit/pairs/release_s3v2_23000 release_s3v2_023000 "release s3_v2 23,000 (the pair on the robot)"
  best=$(head -1 $T/runs/pbt_status.txt | sed -n 's/.*best eligible: \([^)]*\)).*/\1/p')
  if [ -n "$best" ] && [ "$best" != None ]; then it=$(newest $best); [ -n "$it" ] && start $T/eval/pair_${best}_$it ${best}_$it "$best $((10#$it)) (best eligible at scoring time)"; fi
  it=$(newest s3_v6z4 1000); [ -n "$it" ] && start $T/eval/pair_s3_v6z4_$it s3_v6z4_$it "s3_v6z4 $((10#$it)) (4x4 test, reference)"
  { for f in $(ls $E/*/scorecard.md 2>/dev/null); do cat $f; echo; done; for f in regraded_events.md late_maps.md solid_vs_hfield.md; do [ -f $E/$f ] && { cat $E/$f; echo; }; done; } | $U tee $E/scorecards.md > /dev/null
  sleep 600
done
