#!/usr/bin/env bash
# Per-export regression check of the stage-3 FINE-TUNE (fresh_run.sh MODE=finetune; coordinator 2026-12-01: "per-export regression
# checks vs the release baseline ... so a drop shows within the first exports"). Node, root, aux slice (started by fresh_run.sh start
# as unit acp-ftscore-<BASE>). Every 10 min:
#   1. the release pair (evalkit/pairs/release_s3v2_23000) is scored ONCE with the node's own evalkit (score_g8.sh), so the baseline
#      and the fine-tune exports share the same eval physics;
#   2. every DONE export pair_s3_<BASE>_<it> (exports every 250) is scored with score_g8.sh (STUDENTS=y3: perfect maps + the waist
#      student; at most 2 acp-score-* units at once, shared with ops_g8/eval_g8.sh), newest first so a drop shows early;
#   3. regression.md / regression.jsonl in eval_g8/ft_<BASE>/: apparatus perfect-maps and student success, the 4x4 log courses,
#      against the release, and REGRESSION when apparatus perfect maps fall more than DROP (default 4) of 50 under the release
#      (50 trials: Wilson 95 % CI is about +-12 points, so one card is a warning, two in a row is a finding).
# Flat speed / turn rate and the deploy-sim 4x4 / stairs walks come from the desktop: ops/node_score_loop.sh (RUN_NAME=s3_<BASE>).
#   T=... BASE=ft1 bash ft_score.sh
set -u
T=${T:-/mnt/filesystem-g4/tracks/acp}; BASE=${BASE:?}; RN=s3_$BASE; E=$T/eval_g8; O=$E/ft_$BASE; DROP=${DROP:-4}
C=${ACP_CODE:?frozen code}; OPS=$C/ops_g8; U="setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
$U mkdir -p "$O"
start() {   # pair_dir out_name label
  local o=$E/$2; [ -f $o/SCORED ] || [ -f $o/QUEUED ] && return 0
  [ $(systemctl list-units "acp-score-*" --no-legend --state=active | wc -l) -ge 2 ] && return 1
  $U mkdir -p $o; $U touch $o/QUEUED
  systemd-run --unit acp-score-$2 --collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 -p WorkingDirectory=/tmp \
    -E STUDENTS=y3 $U bash -c "bash $OPS/score_g8.sh '$1' '$o' '$3' && touch '$o/SCORED'" > /dev/null 2>&1
}
app() {     # dir name -> "k n"
  local k=0 n=0 l
  for f in "$1"/$2/c*.log; do [ -f "$f" ] || continue; l=$(grep -o "final-station stop: headline [0-9]* / [0-9]*" "$f" | tail -1)
    [ -n "$l" ] && { set -- "$1" "$2" $l; k=$((k + ${6})); n=$((n + ${8})); }; done
  echo "$k $n"
}
while true; do
  start "$T/evalkit/pairs/release_s3v2_23000" release_s3v2_023000 "release s3_v2 23,000 (the pair on the robot)"
  for d in $(ls -d $T/eval/pair_${RN}_* 2>/dev/null | sort -r); do
    [ -f "$d/DONE" ] || continue; it=${d##*_}; start "$d" "${RN}_$it" "fine-tune $RN $((10#$it))" || break
  done
  read bk bn < <(app "$E/release_s3v2_023000" app_perfect); read bsk bsn < <(app "$E/release_s3v2_023000" app_y3)
  { echo "# fine-tune $RN vs release s3_v2 23,000 (node evalkit, score_g8.sh; apparatus 50 seeds, perfect maps / fine_y3_last)"
    echo "release: perfect $bk / $bn, student $bsk / $bsn"
    echo "desktop reference (docs/EVAL.md 2026-12-01, seen map = physics, eval/out/baseline_release_20261201_seenmap): release perfect maps 26 / 50, student clean 42 / 50, student + noise 45 / 50 (old scan: 42 / 42 / 46)"
    echo "| iteration | perfect maps | student y3 | vs release (perfect) | flag |"; echo "|---|---|---|---|---|"
    for o in $(ls -d $E/${RN}_* 2>/dev/null | sort); do
      [ -f "$o/SCORED" ] || continue; it=${o##*_}; read k n < <(app "$o" app_perfect); read sk sn < <(app "$o" app_y3)
      dl=$((k - bk)); fl=ok; [ "$bn" -gt 0 ] && [ "$n" -gt 0 ] && [ $dl -lt -$DROP ] && fl=REGRESSION
      echo "| $((10#$it)) | $k / $n | $sk / $sn | $dl | $fl |"
      grep -q "\"it\": $((10#$it))," "$O/regression.jsonl" 2>/dev/null || echo "{\"it\": $((10#$it)), \"perfect\": [$k, $n], \"student_y3\": [$sk, $sn], \"release_perfect\": [$bk, $bn], \"flag\": \"$fl\"}" | $U tee -a "$O/regression.jsonl" > /dev/null
    done
    echo; for o in $(ls -d $E/${RN}_* 2>/dev/null | sort | tail -3) $E/release_s3v2_023000; do [ -f $o/scorecard.md ] && { cat $o/scorecard.md; echo; }; done
  } | $U tee "$O/regression.md.tmp" > /dev/null && $U mv "$O/regression.md.tmp" "$O/regression.md"
  sleep 600
done
