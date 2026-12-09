"""slab19P2 phase-2 metric from the run's metrics.jsonl (written every iteration by acp/phase2.py):
    p2_metric.py METRICS_JSONL OUT_DIR [IT ...]
-> OUT_DIR/p2_curve.png: planner-vs-cleanup distance p90 and p50 (cm) per group (slab, block stairs, garage, NIST stairs, 4x4) per
   iteration (50-iteration running mean), the share of footholds the cleanup moved, and the share of graded landings dropped from the
   planner labels; OUT_DIR/p2_<IT>.json and a markdown block OUT_DIR/p2_<IT>.md for each IT: means over the 50 iterations up to IT."""
import json
import os
import sys

GROUPS = [("grp_slab", "slab"), ("grp_block_stairs", "block stairs"), ("grp_garage", "garage"), ("grp_nist_stairs", "NIST stairs"), ("grp_4x4", "4x4s"),
          ("all", "all cleanup families")]
KEYS = ("dist_p50", "dist_p90", "moved", "failed", "bad_share", "bad_ts_share", "bad_nose_share", "bad_heel_share", "bad_contact_share")


def load(path):
    rows = []
    for line in open(path):
        if '"p2/' not in line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def window(rows, it, w=50):
    sel = [r for r in rows if it - w < r["it"] <= it]
    out = {}
    for g, _ in GROUPS:
        for k in KEYS:
            v = [r["p2/%s/%s" % (g, k)] for r in sel if r.get("p2/%s/%s" % (g, k)) is not None]
            if v:
                out["%s/%s" % (g, k)] = sum(v) / len(v)
    out["its"] = len(sel)
    return out


def md(it, m):
    L = ["### Planner vs cleanup at %d (mean of %d iterations up to it; training, cleanup on 100 %%)" % (it, m.get("its", 0)), "",
         "| group | planner-cleanup p50 cm | p90 cm | moved | cleanup found nothing | landings dropped from labels (ts / nose / heel / contact) |",
         "|---|---|---|---|---|---|"]
    for g, name in GROUPS:
        f = lambda k, s=100.0, d=1: ("%.*f" % (d, s * m[g + "/" + k])) if (g + "/" + k) in m else "-"   # noqa: E731
        L.append("| %s | %s | %s | %s %% | %s %% | %s %% (%s / %s / %s / %s) |" % (name, f("dist_p50"), f("dist_p90"), f("moved", d=0), f("failed", d=1),
                 f("bad_share", d=0), f("bad_ts_share", d=0), f("bad_nose_share", d=0), f("bad_heel_share", d=0), f("bad_contact_share", d=0)))
    return "\n".join(L) + "\n"


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    its = [r["it"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for g, name in GROUPS:
        for a, k, sc in ((ax[0], "dist_p90", 100), (ax[1], "moved", 100), (ax[2], "bad_share", 100)):
            xs, ys = [], []
            for r in rows:
                v = r.get("p2/%s/%s" % (g, k))
                if v is not None:
                    xs.append(r["it"]); ys.append(v * sc)
            if not ys:
                continue
            k_ = 50
            sm = [sum(ys[max(0, i - k_ + 1):i + 1]) / len(ys[max(0, i - k_ + 1):i + 1]) for i in range(len(ys))]
            a.plot(xs, sm, label=name, lw=2 if g == "all" else 1.2, color="k" if g == "all" else None)
    ax[0].set_title("planner target vs cleaned target, p90 (cm)"); ax[0].axhline(2.0, ls="--", c="grey", lw=0.8)
    ax[1].set_title("footholds the cleanup moved (%)"); ax[2].set_title("graded landings dropped from planner labels (%)")
    for a in ax:
        a.set_xlabel("iteration"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("slab19P2 phase 2: should fall toward 0 as the planner learns the cleaned, rule-passing steps (50-iteration mean)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    src, od = sys.argv[1], sys.argv[2]
    os.makedirs(od, exist_ok=True)
    rows = load(src)
    if rows:
        plot(rows, os.path.join(od, "p2_curve.png"))
    for a in sys.argv[3:]:
        it = int(a)
        m = window(rows, it)
        json.dump(m, open(os.path.join(od, "p2_%d.json" % it), "w"), indent=1)
        open(os.path.join(od, "p2_%d.md" % it), "w").write(md(it, m))
    print("p2 rows %d, last it %s" % (len(rows), rows[-1]["it"] if rows else None))
