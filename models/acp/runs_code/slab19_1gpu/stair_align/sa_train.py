"""slab19P2b training-side stair-alignment metrics: sa_train.py METRICS_JSONL OUT_DIR TITLE -> OUT_DIR/sa_train.md (50-iteration means at
the start, now) and sa_curve.png: per iteration (50-it running mean) yaw error to the desired heading and to the axis (deg), share > 4 / > 15
deg, |lateral| and excess beyond the band (cm), stair_yaw / stair_lat cost per goal step, the gated-zone share of goal steps."""
import json, math, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1]) if '"raw/goal/dbg_sa_zone"' in l]
if not rows:
    sys.exit(0)
it = np.array([r["it"] for r in rows]); z = np.array([max(r.get("raw/goal/dbg_sa_zone", 0), 1e-9) for r in rows])
g = lambda k: np.array([r.get("raw/goal/" + k, 0.0) for r in rows])   # noqa: E731
S = {"yaw err to desired (deg)": np.degrees(g("dbg_sa_eabs") / z), "yaw err to axis (deg)": np.degrees(g("dbg_sa_axabs") / z),
     "share > 4 deg": g("dbg_sa_e4") / z, "share > 15 deg": g("dbg_sa_e15") / z, "|lateral| (cm)": 100 * g("dbg_sa_lat") / z,
     "beyond band (cm)": 100 * g("dbg_sa_latx") / z, "stair_yaw cost / goal step": g("stair_yaw"), "stair_lat cost / goal step": g("stair_lat"),
     "zone share of goal steps": z}
sm = lambda v: np.convolve(v, np.ones(50) / 50, mode="valid") if len(v) >= 50 else v   # noqa: E731
md = ["## Stair alignment in training (%s): 50-iteration means" % sys.argv[3], "", "| metric | first 50 (from %d) | last 50 (to %d) |" % (it[0], it[-1]), "|---|---|---|"]
for k, v in S.items():
    md.append("| %s | %.3f | %.3f |" % (k, v[:50].mean(), v[-50:].mean()))
open(sys.argv[2] + "/sa_train.md", "w").write("\n".join(md) + "\n")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4)); x = it[-len(sm(z)):]
    for k in ("yaw err to desired (deg)", "yaw err to axis (deg)"):
        ax[0].plot(x, sm(S[k]), label=k)
    ax[0].set_title("yaw error on stair flights (gated zone)"); ax[0].legend()
    for k in ("|lateral| (cm)", "beyond band (cm)"):
        ax[1].plot(x, sm(S[k]), label=k)
    ax[1].set_title("lateral offset from the centre line"); ax[1].legend()
    for k in ("share > 4 deg", "share > 15 deg"):
        ax[2].plot(x, sm(S[k]), label=k)
    ax[2].set_title("share of zone steps off the desired heading"); ax[2].legend()
    for a in ax:
        a.set_xlabel("iteration")
    fig.tight_layout(); fig.savefig(sys.argv[2] + "/sa_curve.png", dpi=100)
except Exception as e:  # noqa: BLE001
    print("sa_curve:", e)
print("SA_TRAIN_OK", it[-1])
