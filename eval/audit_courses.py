"""Solid audit of every eval course (user, 2026-11-30: solid objects everywhere - training, eval, deploy simulation).

    python3 eval/audit_courses.py [--out eval/out/solid_audit_courses.json] [--only substring]

Every course the eval can load: the apparatus (ours, nist when present), every ladder step's tests (eval/ladder.py STEPS),
eval/ladder_synth.py (TESTS + EXTRA_TESTS), eval/train_terrains.py TESTS. Per course, after eval/solid_course.ensure (what
eval/x2.py builds): height-field steps outside every box (must be 0), fidelity cells (built surface vs source more than 3 cm
off, away from source edges), solid boxes added. Exit 1 if any course has an uncovered step.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import solid_course as S  # noqa: E402


def courses(only=None):
    from apparatus import Apparatus, data_dir
    import ladder as L
    import ladder_synth as LS
    import train_terrains as T
    out = []
    from apparatus import SLOPE_FIXED
    for a in ("ours", "ours_v4", "ours_s"):            # 2026-12-06: NIST = ours_v4 (r3); ours_v2 / ours_v3 / nist refused (eval/nist_canonical.py)
        if (data_dir() / SLOPE_FIXED.get(a, a) / "route.json").exists():
            out.append(("apparatus:" + a, lambda a=a: Apparatus(a)))
    seen = set()
    for step, tests in L.STEPS.items():
        for t, fn in tests.items():
            if t not in seen:
                seen.add(t); out.append(("ladder:" + t, fn))
    for t, fn in list(LS.TESTS.items()) + list(LS.EXTRA_TESTS.items()):
        if t not in seen:
            seen.add(t); out.append(("ladder_synth:" + t, fn))
    for t, fn in T.TESTS.items():
        if t not in seen:
            seen.add(t); out.append(("train_terrains:" + t, fn))
    return [c for c in out if not only or only in c[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "out" / "solid_audit_courses.json"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--model", action="store_true", help="also compile the eval model (eval/x2.py) and run harness.solid_gate on it")
    a = ap.parse_args()
    rows, bad, t0 = {}, 0, time.time()
    for name, fn in courses(a.only):
        try:
            app = fn()
            n, fb, fs, nb = S.course_report(app)
            if a.model:
                import x2 as X
                import harness
                m = X.build(app).model
                n = max(n, harness.solid_gate(m, app))      # raises on refusal (reported below as an error)
            rows[name] = dict(uncovered_steps=n, fidelity_cells=fb, fidelity_share=round(fs, 5), solid_boxes=nb, stats=app.solid_stats)
            bad += n > 0
            sg = ""
            if name.startswith("apparatus:"):                # 2026-12-04 slope gate: physics within 2 cm of the raster on sloped cells
                ok, r = S.slope_gate(app)
                rows[name]["slope_gate"] = dict(r, passed=bool(ok)); bad += not ok
                sg = "  slope %d of %d over 2 cm (%.2f %%) %s" % (r["over"], r["cells"], 100 * r["share"], "PASS" if ok else "REFUSED")
            print("%-44s uncovered %6d  fidelity %6d (%.3f %%)  solid boxes %5d%s" % (name, n, fb, 100 * fs, nb, sg), flush=True)
        except Exception as e:                       # a course that cannot be built (missing data) is reported, not hidden
            rows[name] = dict(error="%s: %s" % (type(e).__name__, e))
            print("%-44s ERROR %s" % (name, rows[name]["error"][:150]), flush=True)
            if os.environ.get("AUDIT_TRACE"):
                traceback.print_exc()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1, default=float)
    err = sum(1 for r in rows.values() if "error" in r)
    print("courses %d, with uncovered steps or a failed slope gate %d, errors %d, %.0f s -> %s" % (len(rows), bad, err, time.time() - t0, a.out))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
