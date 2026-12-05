"""Route preview for eval/tools/build_app_tiles.py: per family an overview PNG (all routes, numbered) and a sheet (one panel per
route, station headings as arrows), the counts, and review.html. Output stays in the build dir (git-ignored: NIST-derived pictures).

    python eval/tools/preview_app_tiles.py BUILD_DIR
"""
import collections
import json
import os
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from apparatus import Apparatus  # noqa: E402

COL = dict(tour="#1f5fbf", beams="#8a6d00", turns="#7b3fbf", stairs="#e07b00", opening="#2a9d3a", curved="#d6249f", pad="#d62828", uturn="#0aa5a5")


def colour(r):
    if r["kind"] == "pad":
        return COL["pad"]
    if "curved" in r["tags"]:
        return COL["curved"]
    return COL[r["kind"]]


def shape(r):
    return "gamepad" if r["kind"] == "pad" else ("curved" if "curved" in r["tags"] else "straight")


def background(ax, app):
    xs = app.x0 + app.res * np.arange(app.nx); ys = app.y0 + app.res * np.arange(app.ny)
    ax.imshow(app.grid.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="Greys", vmin=-0.2, vmax=1.3, alpha=0.75)
    for b in app.boxes:
        lo, hi = b["lo"], b["hi"]
        if hi[2] - max(lo[2], 0) > 0.3:
            ax.add_patch(plt.Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fill=True, fc="#8b5a2b", ec="none", alpha=0.6))
    for bm in app.route.get("beams", []):
        ax.plot([bm["a"][0], bm["b"][0]], [bm["a"][1], bm["b"][1]], color="#5c3a12", lw=3)
    ax.set_xlim(-1.8, 12.2); ax.set_ylim(-1.2, 3.6); ax.set_aspect("equal")


def draw_route(ax, r, num=True, lw=1.0, arrows=True):
    P = np.array([r["spawn"][:2]] + [[w["x"], w["y"]] for w in r["wps"]])
    c = colour(r)
    ax.plot(P[:, 0], P[:, 1], "-", color=c, lw=lw, alpha=0.85)
    ax.plot(P[0, 0], P[0, 1], "o", color=c, ms=4)
    if num:
        ax.text(P[0, 0], P[0, 1] + 0.08, str(r["no"]), color=c, fontsize=7, weight="bold")
    if arrows:
        for w in r["wps"]:
            if w["kind"] in ("station", "turn"):
                h = np.radians(w["heading_deg"])
                ax.annotate("", xy=(w["x"] + 0.28 * np.cos(h), w["y"] + 0.28 * np.sin(h)), xytext=(w["x"], w["y"]),
                            arrowprops=dict(arrowstyle="->", color="k" if w["kind"] == "station" else "#555", lw=0.9))


def counts(routes):
    c = dict(kind=collections.Counter(r["kind"] for r in routes), shape=collections.Counter(shape(r) for r in routes))
    c["entry_exit"] = collections.Counter(t for r in routes for t in r["tags"] if t.startswith("in_"))
    up = sum("stairs_up" in r["tags"] for r in routes); dn = sum("stairs_down" in r["tags"] for r in routes)
    both = sum("stairs_up" in r["tags"] and "stairs_down" in r["tags"] for r in routes)
    c["stairs"] = dict(up=up, down=dn, both=both, any=sum(("stairs_up" in r["tags"]) or ("stairs_down" in r["tags"]) for r in routes))
    ta = collections.Counter(); ts = collections.Counter(); ut = collections.Counter()
    for r in routes:
        for t, s in r["turns_done"]:
            if "|uturn" in s:
                ut["at %s" % s.split("|")[0]] += 1; ut["dir " + ("left" if t > 0 else "right")] += 1
                ut["in gamepad routes"] += r["kind"] == "pad"; ut["total"] += 1
                continue
            ta["%d %s" % (abs(t), "left" if t > 0 else "right")] += 1; ts[s] += 1
    c["uturns_at_rail"] = ut
    c["gamepad_stairs"] = sum(r["kind"] == "pad" and ("stairs_up" in r["tags"] or "stairs_down" in r["tags"]) for r in routes)
    c["uturn_routes"] = dict(square=sum("uturn" in r["tags"] for r in routes), angled=sum("uturn_angled" in r["tags"] for r in routes))
    c["turn_angle"], c["turn_surface"] = ta, ts
    c["levels"] = collections.Counter(r["level"] for r in routes)
    return c


def main():
    B = pathlib.Path(sys.argv[1])
    rep = json.load(open(B / "build_report.json"))
    html = ["<html><head><meta charset='utf-8'><title>Apparatus training routes 2026-12-03</title><style>body{font-family:sans-serif;max-width:1500px;margin:auto}"
            "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:2px 6px}img{max-width:100%}</style></head><body>",
            "<h1>Apparatus training routes (ext_app_ours, ext_app_nist)</h1><p>Colours: <b style='color:%s'>tour</b>, <b style='color:%s'>turn drill</b>, "
            "<b style='color:%s'>stairs</b>, <b style='color:%s'>door/gate</b>, <b style='color:%s'>curved (any kind)</b>, <b style='color:%s'>gamepad</b>. "
            "Black arrows: station target heading; grey arrows: in-place turn steps. Number at each route's spawn. Held-out eval routes are not "
            "among these.</p>" % (COL["tour"], COL["turns"], COL["stairs"], COL["opening"], COL["curved"], COL["pad"])]
    allc = {}
    for fam, F in rep["families"].items():
        os.environ["APP_ROUTE"] = "route.json"
        app = Apparatus(F["apparatus"])
        routes = F["routes"]
        for r in routes:
            r["turns_done"] = r["turns"]          # build_app_tiles records only the turns it wrote
        c = counts(routes); allc[fam] = c
        fig, ax = plt.subplots(figsize=(20, 7.5))
        background(ax, app)
        for r in routes:
            draw_route(ax, r, arrows=True, lw=0.9)
        ax.set_title("%s: %d routes (numbers at spawns)" % (fam, len(routes)))
        fig.tight_layout(); fig.savefig(B / ("routes_%s.png" % fam), dpi=90); plt.close(fig)
        nc = 5; nr = int(np.ceil(len(routes) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(nc * 6.2, nr * 2.5))
        for a in axs.ravel():
            a.axis("off")
        for a, r in zip(axs.ravel(), routes):
            a.axis("on"); background(a, app); draw_route(a, r, num=False, lw=1.6)
            a.set_xticks([]); a.set_yticks([])
            a.set_title("#%d %s L%d %.1f m %s" % (r["no"], r["kind"], r["level"], r["length_m"],
                                                 " ".join(t for t in r["tags"] if t not in ("pad",))), fontsize=8)
        fig.tight_layout(); fig.savefig(B / ("sheet_%s.png" % fam), dpi=70); plt.close(fig)
        html.append("<h2>%s (%s): %d routes</h2>" % (fam, F["apparatus"], len(routes)))
        html.append("<p>by kind %s; shape %s; entry/exit %s; stairs %s<br>turns by angle %s; by surface %s; levels %s<br>U-turns at the rail %s; U-turn routes %s; gamepad routes over the stairs %d</p>" % (
            dict(c["kind"]), dict(c["shape"]), dict(c["entry_exit"]), c["stairs"], dict(c["turn_angle"]), dict(c["turn_surface"]), dict(sorted(c["levels"].items())),
            dict(c["uturns_at_rail"]), c["uturn_routes"], c["gamepad_stairs"]))
        html.append("<p>door clear band y %s, gate clear band y %s; held out: %s</p>" % (F["door_band"], F["gate_band"], ", ".join(F["heldout"])))
        html.append("<img src='routes_%s.png'><img src='sheet_%s.png'>" % (fam, fam))
        html.append("<table><tr><th>#</th><th>kind</th><th>shape</th><th>level</th><th>m</th><th>wps</th><th>tags</th><th>turns (deg, surface)</th></tr>")
        for r in routes:
            html.append("<tr><td>%d</td><td>%s</td><td>%s</td><td>%d</td><td>%.1f</td><td>%d</td><td>%s</td><td>%s</td></tr>" % (
                r["no"], r["kind"], shape(r), r["level"], r["length_m"], r["n_wp"], " ".join(r["tags"]),
                ", ".join("%+d %s" % (t, s) for t, s in r["turns_done"])))
        html.append("</table>")
    html.append("</body></html>")
    open(B / "review.html", "w").write("\n".join(html))
    json.dump({f: {k: dict(v) if isinstance(v, collections.Counter) else v for k, v in c.items()} for f, c in allc.items()},
              open(B / "counts.json", "w"), indent=1, default=str)
    print(json.dumps({f: {k: dict(v) if isinstance(v, collections.Counter) else v for k, v in c.items()} for f, c in allc.items()}, default=str))


if __name__ == "__main__":
    main()
