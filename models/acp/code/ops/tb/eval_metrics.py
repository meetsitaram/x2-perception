"""Desktop helper for ops/tb (2026-12-01): checkpoint eval scores as a TensorBoard run, x axis = training iteration.
User: "mean stumble penalty - thats a good metric" -> the eval's success, clean share and mean stumble penalty (docs/EVAL.md "Side hits
and the stumble penalty") per checkpoint, for the four evals: apparatus 50 seeds and the 306 routes, each plain and with the training's
strike perturbation (STRIKE_PERT=config).
  python ops/tb/eval_metrics.py EVAL_OUT_DIR OUT_TB_DIR [--run s3_ft1]    (re-run any time; already written points are skipped)
Reads, under EVAL_OUT_DIR (eval/out): <tag>_<IT>_perfect/apparatus, <tag>_<IT>_routes.log, <tag>_<IT>_strike/apparatus,
<tag>_<IT>_strike_routes.log (ft1_watch/watch2.sh layout), plus the release (iteration 23000) and 24,250 from the first runs of 2026-12-01."""
import glob, json, os, re, sys
from torch.utils.tensorboard import SummaryWriter

src, out = sys.argv[1], sys.argv[2]
LINE = re.compile(r"(tp_\S+) headline (\d).*?clean +(\d+), penalty ([0-9.]+)")


def app(d):
    rs = [t for f in glob.glob(os.path.join(d, "perfect_*", "results.json")) for t in json.load(open(f))]
    if len(rs) < 50 or not os.path.exists(os.path.join(d, "DONE")) and len(rs) < 50:
        return None
    n = len(rs)
    return dict(success=sum(bool(t.get("success")) for t in rs) / n, clean=sum(bool(t.get("clean")) for t in rs) / n,
                stumble_penalty=sum(float(t.get("stumble_penalty", 0)) for t in rs) / n)


def routes(log):
    if not os.path.exists(log) or not os.path.exists(log[:-4] + ".DONE"):
        return None
    seen = {}
    for l in open(log, errors="ignore"):
        m = LINE.search(l)
        if m:
            seen[m.group(1)] = (int(m.group(2)), int(m.group(3)), float(m.group(4)))
    if not seen:
        return None
    v = list(seen.values()); n = len(v)
    return dict(passed=sum(a for a, _, _ in v) / n, clean=sum(1 for a, c, _ in v if a and c) / n, stumble_penalty=sum(p for _, _, p in v) / n,
                routes_walked=n)


pts = {}   # it -> {prefix: dict}
for d in glob.glob(os.path.join(src, "ft1_*_perfect")):
    it = int(re.search(r"ft1_(\d+)_perfect", d).group(1))
    pts.setdefault(it, {})["eval_apparatus"] = app(os.path.join(d, "apparatus"))
for d in glob.glob(os.path.join(src, "ft1_*_strike")):
    it = int(re.search(r"ft1_(\d+)_strike$", d).group(1))
    pts.setdefault(it, {})["eval_apparatus_strike"] = app(os.path.join(d, "apparatus"))
for f in glob.glob(os.path.join(src, "ft1_*_routes.log")):
    m = re.search(r"ft1_(\d+)_(strike_)?routes\.log", f)
    pts.setdefault(int(m.group(1)), {})["eval_routes_strike" if m.group(2) else "eval_routes"] = routes(f)
# first runs of 2026-12-01 (before watch2.sh): release at 23000, 24,250
pts.setdefault(23000, {}).update(eval_apparatus=app(os.path.join(src, "baseline_release_20261201_seenmap", "apparatus")),
                                 eval_routes=routes(os.path.join(src, "routes_20261201", "release.log")),
                                 eval_apparatus_strike=app(os.path.join(src, "strike_20261201", "release", "apparatus")),
                                 eval_routes_strike=routes(os.path.join(src, "strike_20261201", "release.routes.log")))
p = pts.setdefault(24250, {})
for k, v in (("eval_routes", routes(os.path.join(src, "routes_20261201", "ft1_024250.log"))),
             ("eval_apparatus_strike", app(os.path.join(src, "strike_20261201", "ft1_024250", "apparatus"))),
             ("eval_routes_strike", routes(os.path.join(src, "strike_20261201", "ft1_024250.routes.log")))):
    p[k] = p.get(k) or v

os.makedirs(out, exist_ok=True)
mark = os.path.join(out, ".done")
done = set(json.load(open(mark))) if os.path.exists(mark) else set()
w = SummaryWriter(out)
n = 0
for it in sorted(pts):
    for pre, vals in pts[it].items():
        if not vals:
            continue
        for k, v in vals.items():
            key = f"{pre}/{k}@{it}"
            if key in done:
                continue
            w.add_scalar(f"{pre}/{k}", v, it); done.add(key); n += 1
w.flush(); w.close()
json.dump(sorted(done), open(mark, "w"))
print(f"eval_metrics: {n} new points, {len(pts)} checkpoints")
