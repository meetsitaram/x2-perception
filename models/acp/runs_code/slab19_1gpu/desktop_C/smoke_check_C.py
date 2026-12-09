"""slab19C smoke gate: python smoke_check_C.py SMOKE_RUN_DIR OUT_DIR -> OUT_DIR/SMOKE_OK or SMOKE_FAILED (+ smoke_summary.txt).
= smoke_check_slab19.py (rows, finite core and slab/* metrics, slab share > 90 %, iter_s <= 13 s, planner hash unchanged, realism gate,
per-swing miss share < 0.90), plus the slab19C switches proven live: slab/top_support_* logged and finite, the slab_topsup term logged,
and desc_land firing on the slab tiles (raw/goal/app_desc_land > 0 in some row; arm B logged 0 there because DESC_FAMS excluded the slab)."""
import json, math, os, subprocess, sys
N, O = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
base = os.path.join(here, "smoke_check_slab19.py")
base = base if os.path.exists(base) else os.path.join(here, "..", "smoke_check_slab19.py")
r = subprocess.run([sys.executable, base, N, O], capture_output=True, text=True)
base_ok = os.path.exists(os.path.join(O, "SMOKE_OK"))
rows = [json.loads(l) for l in open(N + "/metrics.jsonl") if l.strip()]
def vals(k):
    return [r_[k] for r_ in rows if isinstance(r_.get(k), (int, float))]
ts = {k: vals(k) for k in ("slab/top_support_share_p10/all", "slab/top_support_share_p50/all", "slab/top_support_lt75_share/all",
                           "slab/top_support_stance_steps/all")}
topsup_raw = vals("raw/goal/slab_topsup")
dl = vals("raw/goal/app_desc_land")
dland = {k: vals(k) for k in ("slab/down_land_heel_p50_cm/all", "slab/down_land_toe_p50_cm/all")}
m = lambda v: round(sum(v) / len(v), 4) if v else None   # noqa: E731
lines = ["top_support logs: " + ", ".join("%s %s (%d rows)" % (k.split("/")[1], m(v), len(v)) for k, v in ts.items()),
         "raw/goal/slab_topsup mean %s (%d rows)" % (m(topsup_raw), len(topsup_raw)),
         "raw/goal/app_desc_land max %s, rows > 0: %d of %d" % (max(dl) if dl else None, sum(1 for x in dl if x > 0), len(dl)),
         "down_land: " + ", ".join("%s %s" % (k.split("/")[1], m(v)) for k, v in dland.items())]
ok_c = (all(v and all(math.isfinite(x) for x in v) for v in ts.values()) and bool(topsup_raw) and all(math.isfinite(x) for x in topsup_raw)
        and any(x > 0 for x in dl))
lines.append("slab19C checks: " + ("OK" if ok_c else "FAILED"))
ok = base_ok and ok_c
with open(O + "/smoke_summary.txt", "a") as f:
    f.write("\n".join(lines) + "\nVERDICT C " + ("OK" if ok else "FAILED") + "\n")
if not ok and base_ok:
    os.rename(O + "/SMOKE_OK", O + "/SMOKE_FAILED")
print(r.stdout[-3000:]); print("\n".join(lines)); print("VERDICT C", "OK" if ok else "FAILED")
