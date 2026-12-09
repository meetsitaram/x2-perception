#!/usr/bin/env bash
# slab19D regression watch + best pair (coordinator 2026-12-06; = regress_watch_C.sh on D's primary score). Every 10 min: for the D pairs
# scored by loop_D.sh (eval/out/slab19D/broad/D<it>_slab_det.json: deterministic toe-rule misses / planned step-ups with a 95 % Wilson
# CI), a REGRESSION line (eval/out/slab19D/REGRESSION and acp2 dev/slab19D8/chain.status) when a pair's CI lies wholly above the best
# earlier pair's CI; BEST = the pair with the lowest miss share whose CI separates from every other pair's (else the earliest of the
# overlapping lowest group, i.e. no claimed improvement), written to eval/out/slab19D/BEST with the numbers. Unit: slab19D-regress.
set -u
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=$REPO/eval/out/slab19D; mkdir -p $O
while true; do
  L=$(python3 - "$O" <<'PY'
import glob, json, os, re, sys
O = sys.argv[1]
pts = []
for p in glob.glob(O + "/broad/D[0-9]*_slab_det.json"):
    it = int(re.findall(r"/D(\d+)_slab_det", p)[0])
    a = json.load(open(p))["all"]
    pts.append((it, a["toe_share"], a["toe_ci_wilson"][0], a["toe_ci_wilson"][1], a.get("toe_n")))
pts.sort()
seen = open(O + "/REGRESSION").read() if os.path.exists(O + "/REGRESSION") else ""
best = None
for it, s, lo, hi, n in pts:
    if best is not None and lo > best[3] and f"it{it}:" not in seen:
        print(f"REGRESSION it{it}: toe misses {100 * s:.0f} % (CI {100 * lo:.0f}-{100 * hi:.0f}) vs best {best[0]} {100 * best[1]:.0f} % (CI {100 * best[2]:.0f}-{100 * best[3]:.0f})")
    if best is None or hi < best[2]:
        best = (it, s, lo, hi)
if best:
    open(O + "/BEST", "w").write(f"best pair {best[0]}: toe misses {100 * best[1]:.0f} % (CI {100 * best[2]:.0f}-{100 * best[3]:.0f}); pairs {[p[0] for p in pts]}\n")
PY
)
  if [ -n "$L" ]; then
    echo "$L" | while read -r line; do
      echo "$(date -u +%FT%TZ) $line" >> $O/REGRESSION
      A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
      timeout 60 ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 $A "echo '$(date -u +%FT%TZ) $line' >> /mnt/filesystem-g4/tracks/acp/dev/slab19D8/chain.status" || true
    done
  fi
  sleep 600
done
