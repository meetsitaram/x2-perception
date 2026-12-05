#!/usr/bin/env bash
# Late-map A/B scoring (2026-11-30): s3_v6z4 (no late maps) and s3_v6z4_lm (late maps the only difference), both on data v5s.
# Their exports every 250 iterations; each new export of either gets a card (perfect maps, fine_y3_last and fine_w3 in the loop) and a
# reduced delay sweep (acp_log_L1 / L2 and the 72 4x4 routes at 0 and 100 ms map delay). Newest first if behind.  sudo bash twin_score.sh
set -u
T=/mnt/filesystem-g4/tracks/acp; E=$T/eval_g8/twins; OPS=$T/ops_g8; U="setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
$U mkdir -p $E
until [ -d $T/runs/s3_v6z4_lm ] && systemctl is-active --quiet acp-s3_v6z4_lm; do sleep 60; done
for r in s3_v6z4 s3_v6z4_lm; do                                  # exports every 250 iterations for the two twins
  systemctl stop acp-export-$r 2>/dev/null
  systemd-run --unit acp-export-$r --collect --slice=acp-aux.slice -p AllowedCPUs=64-95,160-191 -p Nice=19 -E HOME=/opt/acp_home -E PATH=/usr/local/bin:/usr/bin:/bin \
    -E CUDA_VISIBLE_DEVICES= -E RUN_NAME=$r -E EXPORT_EVERY=250 -E ACP_CODE=$T/runs/$r/code_frozen setpriv --reuid=1001 --regid=1001 --clear-groups bash $OPS/export_g8.sh > /dev/null 2>&1
done
start=$(ls $T/runs/s3_v6z4_lm/ckpt_*.pt 2>/dev/null | sort | head -1 | sed 's/.*ckpt_0*//; s/.pt//'); start=${start:-0}
while true; do
  for r in s3_v6z4 s3_v6z4_lm; do
    it=$(ls -d $T/eval/pair_${r}_* 2>/dev/null | sort | while read d; do i=${d##*_}; [ -f $d/DONE ] && [ $((10#$i)) -gt $start ] && echo $i; done | tail -1)
    [ -z "$it" ] && continue
    o=$E/${r}_$it; { [ -f $o/SCORED ] || [ -f $o/RUNNING ]; } && continue
    $U mkdir -p $o; $U touch $o/RUNNING
    $U STUDENTS="y3 w3" bash $OPS/score_g8.sh $T/eval/pair_${r}_$it $o "$r $((10#$it)) (late-map A/B, data v5s)" > $o/score.out 2>&1
    $U bash $OPS/regrade.sh $o > /dev/null 2>&1
    $U bash $OPS/delay_sweep_small.sh $o/sweep $r=$T/eval/pair_${r}_$it > /dev/null 2>&1
    $U rm -f $o/RUNNING
  done
  sleep 300
done
