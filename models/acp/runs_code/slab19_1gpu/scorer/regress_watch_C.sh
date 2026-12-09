#!/usr/bin/env bash
# slab19C regression watch (coordinator 2026-12-06, after arm B regressed between 34,000 and 34,500): every 10 min, for each pair of
# consecutive scored checkpoints in eval/out/slab19C (score_<it>.json, planner + cleanup single step, start 0.4 m), if the lead-toe height
# over the top at the face line (toe_at_0.00 p50) drops by more than 5 cm, append a REGRESSION line to acp2 dev/slab19C/chain.status
# and to eval/out/slab19C/REGRESSION (read by the coordinator at its refresh). Every pair is kept; the best checkpoint is picked, not the last.
# Runs as the systemd --user unit slab19C-regress (no GPU, a few seconds of CPU per poll).
set -u
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=$REPO/eval/out/slab19C; mkdir -p $O
while true; do
  L=$(python3 - "$O" <<'EOF'
import glob, json, os, sys
O = sys.argv[1]
pts = []
for p in sorted(glob.glob(O + "/score_*.json"), key=lambda p: int(os.path.basename(p)[6:-5])):
    try:
        v = json.load(open(p))["groups"]["clean/single"]["by_start"]["r0.4"].get("toe_at_0.00_p50")
    except Exception:
        continue
    if v is not None:
        pts.append((int(os.path.basename(p)[6:-5]), v))
seen = set(open(O + "/REGRESSION").read().split()) if os.path.exists(O + "/REGRESSION") else set()
for (a, va), (b, vb) in zip(pts, pts[1:]):
    if va - vb > 0.05 and f"it{b}:" not in seen:
        print(f"REGRESSION it{b}: toe over the top at the face from 0.4 m p50 {100 * va:+.1f} cm at {a} -> {100 * vb:+.1f} cm at {b} (drop > 5 cm)")
EOF
)
  if [ -n "$L" ]; then
    echo "$L" | while read -r line; do
      echo "$(date -u +%FT%TZ) $line" >> $O/REGRESSION
      A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
      timeout 60 ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 $A "echo '$(date -u +%FT%TZ) $line' >> /mnt/filesystem-g4/tracks/acp/dev/slab19C/chain.status" || true
    done
  fi
  sleep 600
done
