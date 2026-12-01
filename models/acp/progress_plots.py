"""Progress plots of a run (2026-11-30; user: "for all the metrics we mapped the new features to, we need plots and see improvements
over time"). Re-drawn after every scored export by score_summary.py; works for any run folder (desktop straight-4x4 run, node run).

  <prefix>_metrics.png   deploy-sim metrics vs training iteration: per export the mean of the 3 walks with min / max bars; dashed =
                         the release pair on the same 3 walks (BASELINE summary.json), dotted = the user's target crossings (g0.9 beams
                         2-7, the same metric function); first panel = good / mixed / bad crossings out of 30 (stacked bars)
  <prefix>_training.png  from <run>/metrics.jsonl: each approach term's share of the total reward, the two constraint rates (and their
                         EMA) vs targets, the multipliers, goal success, flat-walk / turn finish (guard), stand-still share (freeze guard)

    python3 models/acp/progress_plots.py <run dir>      (PLOT_PREFIX, default models/acp/straight4x4_progress; BASELINE)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import os as _os
if _os.environ.get("PLOT_DARK", "1") == "1":   # dark plots for night review (user, 2026-11-30)
    plt.style.use("dark_background")
INK = "w" if _os.environ.get("PLOT_DARK", "1") == "1" else "k"   # baseline / reference lines: visible on the dark style
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_summary as S  # noqa: E402

REF = os.path.join(HERE, "sim_drive_beams10_20261130", "goal_len", "g0.9")
PANELS = [("clean_share", "clean share (no contact)", ""), ("face_before_lift_lead", "near-face hit before lift: LEAD (per beam)", ""),
          ("face_before_lift_trail", "near-face hit before lift: TRAIL (per beam)", ""),
          ("land_short_lead", "land short (far face / far edge): LEAD (per beam)", ""),
          ("land_short_trail", "land short (far face / far edge): TRAIL (per beam)", ""), ("stance_gap_lead_med", "last stance gap LEAD median", "cm"),
          ("stance_gap_lead_p10", "last stance gap LEAD p10", "cm"), ("stance_gap_trail_med", "last stance gap TRAIL median", "cm"),
          ("stance_gap_trail_p10", "last stance gap TRAIL p10", "cm"), ("liftoff_gap_lead_med", "lift-off gap LEAD median", "cm"),
          ("liftoff_gap_trail_med", "lift-off gap TRAIL median", "cm"), ("clearance_lead_med", "sole clearance over top LEAD median", "cm"),
          ("clearance_trail_med", "sole clearance over top TRAIL median", "cm"), ("approach_mps", "approach speed (median)", "m/s"),
          ("top_touches_per_beam", "top touches per beam", ""), ("strikes", "strikes per walk (perturbation)", ""),
          ("holds", "holds per walk (perturbation)", ""), ("approach_score_per_beam", "approach score per beam (training terms)", "")]


def deploy_png(run, prefix):
    rows = [json.loads(l) for l in open(os.path.join(run, "deploy_scores.jsonl"))] if os.path.exists(os.path.join(run, "deploy_scores.jsonl")) else []
    rows.sort(key=lambda r: r["iteration"])
    bp = os.environ.get("BASELINE", os.path.join(HERE, "straight4x4_baseline", "summary.json"))
    base = json.load(open(bp)) if os.path.exists(bp) else None
    tgt = S.metrics(REF, beams=range(2, 8)) if os.path.exists(os.path.join(REF, "approach_metrics.json")) else {}
    fig, axs = plt.subplots(5, 4, figsize=(24, 24)); axs = axs.ravel()
    its = [r["iteration"] for r in rows]
    ax = axs[0]
    if rows:
        g = np.array([[r["totals"]["good"], r["totals"]["mixed"], r["totals"]["bad"]] for r in rows], float)
        x = np.arange(len(rows)); bot = np.zeros(len(rows))
        for j, (nm, c) in enumerate((("good", "#2a9d48"), ("mixed", "#e0a800"), ("bad", "#c0392b"))):
            ax.bar(x, g[:, j], bottom=bot, color=c, label=nm); bot += g[:, j]
        ax.set_xticks(x); ax.set_xticklabels([str(i) for i in its], rotation=60, fontsize=8)
    if base:
        ax.axhline(base["totals"]["good"], ls="--", c=INK, label="release: good %d of %d" % (base["totals"]["good"], base["totals"]["beams"]))
    if tgt:
        ax.axhline(30 * tgt["good"] / max(tgt["beams"], 1), ls=":", c="g", label="target (g0.9 beams 2-7): all good")
    ax.set_title("crossings graded (3 walks x 10 = 30)"); ax.legend(fontsize=8); ax.set_ylim(0, 31)
    for ax, (k, title, unit) in zip(axs[1:], PANELS):
        pts = [(r["iteration"], r["agg"][k]) for r in rows if k in r.get("agg", {})]
        if pts:
            x = [p[0] for p in pts]; m = np.array([p[1]["mean"] for p in pts])
            lo = m - np.array([p[1]["min"] for p in pts]); hi = np.array([p[1]["max"] for p in pts]) - m
            ax.errorbar(x, m, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="o-", capsize=3, label="export (mean, min-max of 3 walks)")
        if base and k in base.get("agg", {}):
            ax.axhline(base["agg"][k]["mean"], ls="--", c=INK, label="release %.2f" % base["agg"][k]["mean"])
        if tgt.get(k) is not None:
            ax.axhline(tgt[k], ls=":", c="g", label="target g0.9 b2-7 %.2f" % tgt[k])
        ax.set_title(title + (" (%s)" % unit if unit else ""), fontsize=10); ax.set_xlabel("iteration"); ax.legend(fontsize=7)
    for ax in axs[1 + len(PANELS):]:
        ax.axis("off")
    fig.suptitle("%s: deploy-sim scoring per export (10 straight solid 4x4s, 3 fixed walks, perfect maps, strike perturbation on)" % os.path.basename(run.rstrip("/")))
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(prefix + "_metrics.png", dpi=70); plt.close(fig)


def training_png(run, prefix):
    p = os.path.join(run, "metrics.jsonl")
    rows = []
    if os.path.exists(p):
        with open(p) as f:
            for i, l in enumerate(f):
                try:
                    rows.append(json.loads(l))
                except Exception:
                    pass
    if not rows:
        return
    step = max(1, len(rows) // 1500)
    rows = rows[::step]
    it = np.array([r["it"] for r in rows])
    col = lambda k: np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in rows], float)
    def sm(y, k=20):                    # moving mean over finite points, normalised at the ends (no zero padding)
        y = np.asarray(y, float); ok = np.isfinite(y)
        if len(y) <= k or not ok.any():
            return y
        num = np.convolve(np.where(ok, y, 0.0), np.ones(k), mode="same"); den = np.convolve(ok.astype(float), np.ones(k), mode="same")
        return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    fig, axs = plt.subplots(3, 3, figsize=(22, 16)); axs = axs.ravel()
    keys = sorted({k for r in rows for k in r})
    ax = axs[0]
    for k in [k for k in keys if k.startswith("approach/share_")]:
        ax.plot(it, sm(col(k)), label=k.split("share_")[1])
    ax.set_title("approach terms: share of the total reward (smoothed)"); ax.legend(fontsize=7)
    ax = axs[1]
    for k, tg, c in (("stance_gap", 0.2, "C0"), ("face_before_lift", 0.1, "C1"), ("swing_brush", 0.1, "C2")):
        ax.plot(it, col("approach/rate_" + k), c=c, alpha=0.3); ax.plot(it, col("approach/rate_ema_" + k), c=c, label=k + " (EMA)")
        ax.axhline(tg, c=c, ls=":")
    ax.set_title("constraint rates vs targets (dotted)"); ax.legend(fontsize=8)
    ax = axs[2]
    for k in [k for k in keys if k.startswith("approach/lambda_")]:
        ax.plot(it, col(k), label=k.split("lambda_")[1])
    ax.set_title("multipliers (bounded 0.5-2.0 from the 2026-11-30 restart; 0.5-1.0 before)"); ax.legend(fontsize=8)
    ax = axs[3]
    ax.plot(it, sm(col("goal/success")), label="goal success (all)")
    for k in [k for k in keys if k.startswith("goal/success_rate/")]:
        ax.plot(it, sm(col(k)), label=k.split("/")[-1])
    ax.set_title("goal success"); ax.legend(fontsize=8)
    ax = axs[4]
    for k in [k for k in keys if k.startswith("finish/") and ("flat" in k or "turn" in k)]:
        ax.plot(it, sm(col(k)), label=k.split("/", 1)[1])
    ax.set_title("guard: flat-walk / turn reference finish"); ax.legend(fontsize=7)
    ax = axs[5]
    for k in [k for k in keys if k.startswith("zone/still_share")]:
        ax.plot(it, sm(col(k)), label=k)
    for k, c in (("approach/stall_rate", "C3"), ("approach/inplace_rate", "C4")):     # 2026-11-30 restart: must stay near 0
        if k in keys:
            ax.plot(it, sm(col(k)), c=c, label=k)
    ax.set_title("freeze guard: stand-still share, stall / in-place stepping rate (goal envs)"); ax.legend(fontsize=7)
    ax = axs[6]
    for k in [k for k in keys if k.startswith("zone/strikes_per_crossing") or k.startswith("zone/trips_per_crossing")]:
        ax.plot(it, sm(col(k)), label=k)
    ax.set_title("strikes / trips per crossing (training)"); ax.legend(fontsize=7)
    ax = axs[7]
    for k in [k for k in keys if k.startswith("zone/grade_")]:
        ax.plot(it, sm(col(k)), label=k)
    ax.set_title("crossing grades (training, privileged)"); ax.legend(fontsize=7)
    ax = axs[8]
    for nm, c in (("clean", "#2a9d48"), ("bumped", "#e0a800"), ("stalled", "#c0392b")):
        ax.plot(it, sm(col("reward_by_grade/" + nm)), c=c, label="reward per crossing: " + nm)
    ax2 = ax.twinx(); ax2.plot(it, sm(col("reward_per_step")), c=INK, ls="--", label="total reward per step (right)")
    ax.set_title("reward per crossing by grade (training) and total reward"); ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="lower right")
    for a in axs:
        a.set_xlabel("iteration")
    fig.suptitle("%s: training log" % os.path.basename(run.rstrip("/")))
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(prefix + "_training.png", dpi=70); plt.close(fig)


def main():
    run = sys.argv[1]
    prefix = os.environ.get("PLOT_PREFIX", os.path.join(HERE, "straight4x4_progress"))
    deploy_png(run, prefix)
    training_png(run, prefix)
    print("wrote", prefix + "_metrics.png", prefix + "_training.png")


if __name__ == "__main__":
    main()
