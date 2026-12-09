"""slab19E face-line event, offline replay on arcs swings (CPU; coordinator 2026-12-07). For every first-step swing of the 4x4 panel
(log, rise 8.9 cm < GATE_LOWRISE 12 cm) and the slab-up panel (19 cm): the D toe-gate cost per swing (scratchpad gc.py's replay of the
training rule: zone after ADV 1 cm closer than lift-off, 60 / s per 10 cm deficit) and the E face-line event (W_FACELINE x max(0,
top + 6 cm - toe) / 0.10 when the toe front reaches the face line, x >= 0: the arcs x is the toe FRONT (checked: z at the first
x >= 0 equals the analysis' s['at'] on every swing); gc.py's dfront = -x - 0.02 fires 2 cm early, at the lift-off of most swings). The slab panel gets no
face-line event (rise >= 12 cm), so its cost is the D cost.
    python fl_replay_E.py W_FACELINE ARCS.pkl [ARCS.pkl ...]  -> table; asserts scrapes (toe at the face < top + 6 cm) pay > 33.4 at p50,
    swings with the toe >= top + 6 cm at the face line pay 0."""
import pickle
import sys
import numpy as np

W = float(sys.argv[1]); WALK_S = 33.4; dt = 1 / 250.0
ok = True
for fi, f in enumerate(sys.argv[2:]):
    d = pickle.load(open(f, "rb"))
    print("\n##", f.split("/")[-1])
    for pan, need_h, low in (("log", 0.06, True), ("slab_up", 0.10, False)):
        S = [s for s in d["sws"] if s.get("panel") == pan and s.get("step") == 1 and "x" in s]
        rows = []
        for s in S:
            x, z = np.asarray(s["x"]), np.asarray(s["z"]); dfront = -x - 0.02
            d_lift = dfront[0]; dref = min(d_lift, 0.10)
            zone = (dfront <= 0.10) & (dfront >= 0) & ((d_lift > 0.10) | (dfront <= dref - 0.01))
            gate = 60 * np.sum(np.clip(need_h - z, 0, None) * zone / 0.10) * dt
            k = np.nonzero(x >= 0)[0]                               # toe front at the face line (x = arcs toe front; s['at'] is z there)
            if low and len(k):
                zev = float(z[k[0]]); fl = W * max(0.0, 0.06 - zev) / 0.10
            else:
                zev, fl = (float(z[k[0]]) if len(k) else None), 0.0
            rows.append((d_lift + 0.02, zev, gate, fl, (s.get('nface') or 0) + (s.get('nlip') or 0)))
        if not rows:
            continue
        R = np.array([(a, np.nan if b is None else b, c, e, g) for a, b, c, e, g in rows], float)
        ev = ~np.isnan(R[:, 1])
        scr = R[:, 4] > 0; low_ = ev & (R[:, 1] < 0.06) & ~scr; cln = ev & (R[:, 1] >= 0.06)   # scrape = face / lip contact in the swing
        print("%s: n %d, reach the face line %d; D gate cost p50 %.1f mean %.1f; E face-line cost p50 %.1f mean %.1f" % (
            pan, len(R), ev.sum(), np.median(R[:, 2]), R[:, 2].mean(), np.median(R[:, 3]), R[:, 3].mean()))
        if low:
            for lo, hi in ((0, 0.05), (0.05, 0.10), (0.10, 1.0)):
                m = (R[:, 0] >= lo) & (R[:, 0] < hi)
                if m.any():
                    print("  lift-off %2.0f-%3.0f cm: n %2d, scrapes %2d, D gate p50 %5.1f, E face-line p50 %5.1f (scrapes only %s)" % (
                        100 * lo, 100 * hi, m.sum(), (m & scr).sum(), np.median(R[m, 2]), np.median(R[m, 3]),
                        "%.1f" % np.median(R[m & scr, 3]) if (m & scr).any() else "-"))
            if scr.any():
                p = np.median(R[scr, 3]); print("  scrapes (face / lip contact in the swing): n %d, E cost p50 %.1f (> %.1f? %s%s)" % (scr.sum(), p, WALK_S, p > WALK_S, "" if fi == 0 else "; info only, the gate is on the first file")); ok &= (p > WALK_S) or fi > 0
            if low_.any():
                print("  no contact but toe < top + 6 cm at the face line: n %d, E cost p50 %.1f (toe p50 %+.1f cm over the top)" % (low_.sum(), np.median(R[low_, 3]), 100 * np.median(R[low_, 1])))
            if cln.any():
                mx = R[cln, 3].max(); print("  clean (toe >= top + 6 cm): n %d, E cost max %.2f (= 0? %s)" % (cln.sum(), mx, mx == 0)); ok &= mx == 0
print("\nOK" if ok else "\nFAILED"); sys.exit(0 if ok else 1)
