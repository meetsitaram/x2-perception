#!/bin/bash
# smpf checkpoint watcher (2026-12-02): at every 500th checkpoint of smpf_1gpu, append the section-4 window report (ckpt_report.py) to
# ckpt_reports.jsonl and one line to progress.log; WARN line if success fell > 5 points over two checkpoints. Logs only, stops nothing.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; PY=$HOME/acp_env/bin/python; R=$N/ckpt_reports.jsonl
while :; do
  for ck in $(ls $N/ckpt_*.pt 2>/dev/null); do
    it=$((10#$(basename $ck .pt | sed 's/ckpt_//'))); [ $((it % 500)) = 0 ] && [ $it -gt 31500 ] || continue
    grep -q "\"it\": $it," $R 2>/dev/null && continue
    line=$($PY $N/ckpt_report.py $N/metrics.jsonl $N/walks.jsonl $it 2>&1 | tail -1)
    echo "$line" >> $R
    echo "$(date -u +%FT%TZ) ckpt $it window report: $line" | cut -c1-900 >> $N/progress.log
    $PY - "$R" >> $N/progress.log 2>/dev/null <<'EOF'
import json, sys
rs = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
rs = [r for r in rs if r.get("success") is not None]
if len(rs) >= 3 and rs[-3]["success"] - rs[-1]["success"] > 0.05:
    print("WARN success fell %.3f -> %.3f over two checkpoints (it %d -> %d): stop-and-report rule" % (rs[-3]["success"], rs[-1]["success"], rs[-3]["it"], rs[-1]["it"]))
EOF
  done
  { [ -f $N/DONE ] || [ -f $N/FAILED ]; } && exit 0
  sleep 120
done
