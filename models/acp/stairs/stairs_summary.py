"""Stairs course summary per export (2026-11-30): mean over the walks of <out>/walk*/stairs_metrics.json -> <out>/stairs_summary.json,
one row appended to <run>/stairs_scores.jsonl, TensorBoard deploy_stairs/... in <run>/tb at the export's iteration, a line in STAIRS_MD
(default models/acp/all8_stairs.md) and the plot <PLOT_PREFIX>_stairs.png (good / mixed / bad bars per export with the release line,
and the per-foot medians over iterations).
    python stairs_summary.py <out dir> <iteration> <run dir or -> [label]"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ACP = os.path.dirname(HERE)
MD = os.environ.get("STAIRS_MD", os.path.join(ACP, "all8_stairs.md"))
KEYS = ("stance_gap_cm", "liftoff_gap_cm", "clear_cm", "overhang_cm")


def summarise(O):
    walks = sorted(glob.glob(os.path.join(O, "walk*", "stairs_metrics.json")))
    W = [json.load(open(w)) for w in walks]
    tot = {k: int(sum(w["totals"][k] for w in W)) for k in ("good", "mixed", "bad", "risers")}
    agg = {}
    for role in ("lead", "trail"):
        for k in KEYS:
            xs = [r[role][k] for w in W for r in w["risers"] if r[role].get(k) is not None]
            agg["%s_%s_med" % (k.replace("_cm", ""), role)] = float(np.median(xs)) if xs else None
        agg["riser_hit_%s" % role] = float(np.mean([bool(r[role].get("riser_hit")) for w in W for r in w["risers"]])) if W else None
        agg["hit_before_lift_%s" % role] = float(np.mean([bool(r[role].get("hit_before_lift")) for w in W for r in w["risers"]])) if W else None
        agg["nose_scrape_%s" % role] = float(np.mean([bool(r[role].get("nose_scrape")) for w in W for r in w["risers"]])) if W else None
    for fl in "AB":
        g = [r["grade"] for w in W for r in w["risers"] if r["flight"] == fl]
        agg["good_share_%s" % fl] = g.count("GOOD") / len(g) if g else None
    agg["completed"] = float(np.mean([w["completed"] for w in W])) if W else None
    agg["fell"] = float(np.mean([w["fell"] for w in W])) if W else None
    return dict(totals=tot, agg=agg, walks=len(W))


def plot(run, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if os.environ.get("PLOT_DARK", "1") == "1":
        plt.style.use("dark_background")
    ink = "w" if os.environ.get("PLOT_DARK", "1") == "1" else "k"
    p = os.path.join(run, "stairs_scores.jsonl")
    rows = sorted((json.loads(l) for l in open(p)), key=lambda r: r["iteration"]) if os.path.exists(p) else []
    bp = os.environ.get("STAIRS_BASELINE", os.path.join(HERE, "baseline_release", "stairs_summary.json"))
    base = json.load(open(bp)) if os.path.exists(bp) else None
    fig, axs = plt.subplots(2, 4, figsize=(24, 10)); axs = axs.ravel()
    x = np.arange(len(rows)); its = [str(r["iteration"]) for r in rows]
    ax = axs[0]; bot = np.zeros(len(rows))
    for k, c in (("good", "#2a9d48"), ("mixed", "#e0a800"), ("bad", "#c0392b")):
        v = np.array([r["totals"][k] for r in rows], float); ax.bar(x, v, bottom=bot, color=c, label=k); bot += v
    if base:
        ax.axhline(base["totals"]["good"], ls="--", c=ink, label="release: good %d of %d" % (base["totals"]["good"], base["totals"]["risers"]))
    ax.set_xticks(x); ax.set_xticklabels(its, rotation=60, fontsize=8); ax.set_title("stairs risers graded (walks x 10)"); ax.legend(fontsize=8)
    pan = [("stance_gap", "last stance gap (median, cm)"), ("liftoff_gap", "lift-off gap (median, cm)"), ("clear", "clearance over the nose (median, cm)"),
           ("overhang", "heel overhang at landing (median, cm)"), ("riser_hit", "riser contact share"), ("hit_before_lift", "riser contact before lift share")]
    for ax, (k, title) in zip(axs[1:], pan):
        for role, c, ls in (("lead", "C0", "-"), ("trail", "C1", "--")):
            key = "%s_%s" % (k, role) if k in ("riser_hit", "hit_before_lift") else "%s_%s_med" % (k, role)
            ax.plot(x, [r["agg"].get(key) if r["agg"].get(key) is not None else np.nan for r in rows], ls, color=c, marker="o", label=role)
            if base and base["agg"].get(key) is not None:
                ax.axhline(base["agg"][key], color=c, ls=":", lw=1, label="release " + role)
        ax.set_xticks(x); ax.set_xticklabels(its, rotation=60, fontsize=8); ax.set_title(title); ax.legend(fontsize=7)
    ax = axs[7]
    for k, c in (("good_share_A", "C2"), ("good_share_B", "C3"), ("completed", "C4"), ("fell", "C5")):
        ax.plot(x, [r["agg"].get(k) if r["agg"].get(k) is not None else np.nan for r in rows], color=c, marker="o", label=k)
    ax.set_xticks(x); ax.set_xticklabels(its, rotation=60, fontsize=8); ax.set_title("good share per flight (A 10 cm, B 15 cm), completed, fell"); ax.legend(fontsize=7)
    fig.suptitle("stairs course (scene stairs2: A 5 x 10 cm / 30 cm treads, B 5 x 15 cm / 28 cm treads), deploy sim, perfect maps")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(prefix + "_stairs.png", dpi=70); plt.close(fig)


def main():
    O, IT, RUN = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    label = sys.argv[4] if len(sys.argv) > 4 else ""
    s = summarise(O); s.update(iteration=IT, label=label)
    json.dump(s, open(os.path.join(O, "stairs_summary.json"), "w"), indent=1)
    a, t = s["agg"], s["totals"]
    f = lambda k: "-" if a.get(k) is None else "%.1f" % a[k]
    line = "| %d | %d / %d / %d of %d | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s |" % (
        IT, t["good"], t["mixed"], t["bad"], t["risers"], f("good_share_A"), f("good_share_B"), f("riser_hit_lead"), f("riser_hit_trail"),
        f("stance_gap_lead_med"), f("stance_gap_trail_med"), f("liftoff_gap_lead_med"), f("liftoff_gap_trail_med"),
        f("clear_lead_med"), f("clear_trail_med"), f("overhang_lead_med"), f("overhang_trail_med"), f("completed"), f("fell"), label)
    if not os.path.exists(MD):
        open(MD, "w").write("# Stairs course: deploy-sim scoring per export\n\nScene stairs2 (two straight solid staircases: A 5 risers x 10 cm, "
                            "treads 30 cm; B 5 x 15 cm, treads 28 cm; up to a 1.2 m landing and down), 2 walks (spawn 0 / -1.0 m, perturbation "
                            "seeds 11 / 12), perfect maps, strike perturbation on; grades by models/acp/stairs/stairs_metrics.py (10 ascending "
                            "risers per walk). Charts: <out>/walk1/stairs.png.\n\n| iteration | good / mixed / bad | good share A / B | riser "
                            "contact lead / trail | stance gap lead / trail (cm) | lift-off gap lead / trail | clearance over nose lead / trail | "
                            "heel overhang lead / trail | completed / fell | label |\n|---|---|---|---|---|---|---|---|---|---|\n")
    open(MD, "a").write(line + "\n"); print(line)
    if RUN != "-":
        with open(os.path.join(RUN, "stairs_scores.jsonl"), "a") as fo:
            fo.write(json.dumps(dict(s, out_dir=O)) + "\n")
        try:
            sys.path.insert(0, os.path.join(ACP, "code"))
            from acp import tblog
            w = tblog.TB(os.path.join(RUN, "tb"))
            v = {"deploy_stairs/" + k: x for k, x in a.items() if x is not None}
            v.update({"deploy_stairs/%s_total" % k: x for k, x in t.items()})
            w.scalars(IT, v); w.close()
        except Exception as e:
            print("tb failed", e)
        plot(RUN, os.environ.get("PLOT_PREFIX", os.path.join(ACP, "all8_progress")))


if __name__ == "__main__":
    main()
