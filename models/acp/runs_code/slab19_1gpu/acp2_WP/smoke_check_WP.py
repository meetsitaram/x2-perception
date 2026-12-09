"""slab19WP in-run smoke gate (2026-12-07): smoke_check_W.py's gates (rows, finite, iteration time, planner frozen = ckpt_start vs the newest
ckpt / latest.pt, realism gate, families, D / E / W terms live) + the pivot term: raw/goal/pivot_on > 0 (judged turns happen),
pivot_skate > 0 and pivot_lift_in > 0 in some row, pivot_land / pivot_lift_out logged and finite.
    python smoke_check_WP.py RUN_DIR OUT_DIR -> OUT_DIR/PIVOT_SMOKE_OK or PIVOT_SMOKE_FAILED (+ pivot_smoke_summary.txt)"""
import json, math, os, subprocess, sys
N, O = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(O, exist_ok=True)
w = subprocess.run([sys.executable, os.path.join(here, "smoke_check_W.py"), N, O], capture_output=True, text=True)
w_ok = os.path.exists(os.path.join(O, "SMOKE_OK"))
rows = [json.loads(l) for l in open(N + "/metrics.jsonl") if l.strip()]
vals = lambda k: [r[k] for r in rows if isinstance(r.get(k), (int, float))]   # noqa: E731
T = ("pivot_on", "pivot_land", "pivot_skate", "pivot_lift_in", "pivot_lift_out")
tv = {t: vals("raw/goal/" + t) for t in T}
logged = all(len(tv[t]) >= 15 and all(math.isfinite(x) for x in tv[t]) for t in T)
live = all(max(tv[t] or [0]) > 0 for t in ("pivot_on", "pivot_skate", "pivot_lift_in"))
ok = w_ok and logged and live
lines = [w.stdout.strip(), "WP: pivot terms logged %s live %s; means over rows %s" % (
    logged, live, {t: round(sum(v) / len(v), 6) if v else None for t, v in tv.items()}), "VERDICT " + ("OK" if ok else "FAILED")]
for f in ("PIVOT_SMOKE_OK", "PIVOT_SMOKE_FAILED"):
    if os.path.exists(os.path.join(O, f)):
        os.remove(os.path.join(O, f))
open(os.path.join(O, "pivot_smoke_summary.txt"), "w").write("\n".join(lines) + "\n")
open(os.path.join(O, "PIVOT_SMOKE_OK" if ok else "PIVOT_SMOKE_FAILED"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
