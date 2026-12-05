"""Seen vs physical ground height on the common eval's courses (2026-12-01; user: "make sure such discrepancies don't creep up into
training or evals and result in sim to real gap"). Runs eval/seen_map.py audit (the harness's hard check, seen_gate) on each course's
compiled model: physical = rays down into the model's terrain + wall geoms, seen = the height scan the policy gets. --legacy audits the
scan the eval used before 2026-12-01 (the walk raster, or the ladder's scan raster) against the same model.

  PA_ROBOT_DIR=... python tools/audit_seen_phys_eval.py [ours] [ladder:<test> ...] [--all-ladder] [--legacy] [--out OUT.json]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "eval"))


def audit_course(name, legacy=False):
    import ladder, seen_map, x2 as X
    app = ladder.load_course(name)
    old = getattr(app, "scan_height", None) or app.height
    x = X.build(app)                                            # attaches the seen map (eval/seen_map.py)
    if legacy:
        app.scan_height = old
    r = seen_map.audit(x.model, app)
    r["seen"] = "legacy" if legacy else "seen_map"
    r.update(getattr(app, "seen_stats", {}))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("courses", nargs="*"); ap.add_argument("--all-ladder", action="store_true")
    ap.add_argument("--legacy", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    names = a.courses or ["ours"]
    if a.all_ladder:
        import ladder
        names += ["ladder:" + t for s in (1, 2) for t in ladder.STEPS[s]]
    rows = []
    for n in names:
        try:
            r = audit_course(n, a.legacy)
        except Exception as e:                                  # reported, not skipped silently
            r = dict(course=n, error="%s: %s" % (type(e).__name__, str(e)[:300]))
        rows.append(r)
        print(json.dumps(r)[:400], flush=True)
    good = [r for r in rows if "error" not in r]
    print("== eval courses (%s): %d audited (%d errors), %d with points off, %d of %d points off, worst %.2f m"
          % ("legacy scan" if a.legacy else "seen map", len(good), len(rows) - len(good), sum(r["off"] > 0 for r in good),
             sum(r["off"] for r in good), sum(r["n"] for r in good), max([r["worst"] for r in good] + [0.0])))
    if a.out:
        json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
