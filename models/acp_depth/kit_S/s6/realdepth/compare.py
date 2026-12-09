"""Real vs sim student maps and the planner's reach. Real: logged maps (policy.csv). Sim: S4 + R3 38,000 on ours_v4 seed 2000 (student run
and true-map run, ACPD_EXTRA dumps). Sim student error = student h - true h at the same world xy (true heights looked up from the
true-map run's scans, nearest cell within 5 cm). Planner reach on the robot's real proprio/goal with: real map / sim student map / sim
true map / flat map (each shifted to the real row's floor level)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load, replay
from scipy.spatial import cKDTree
O = os.path.expanduser("~/acp_local/student_S/realdepth")
d = load.load(); P = d["plan"]; t = d["t"]
Z = {m: np.load(O + "/sim_%s/extra/ep0001.npz" % m) for m in ("student", "record")}
XS = -0.8 + 0.1 * np.arange(17)
def rel(h):                                     # map relative to its own floor (median)
    return h - np.median(h, -1, keepdims=True)
def bands(dev, lab):
    g = dev.reshape(-1, 17, 11)
    for nm, sl in (("behind x<-0.1", slice(0, 7)), ("near 0..0.3", slice(8, 12)), ("ahead 0.4..0.8", slice(12, 17))):
        v = g[:, sl]
        print("  %-8s %-15s |dev| p50 %4.1f p90 %4.1f cm; > +4 cm %4.1f %%, < -4 cm %4.1f %%" % (lab, nm, 100 * np.median(np.abs(v)), 100 * np.percentile(np.abs(v), 90), 100 * (v > 0.04).mean(), 100 * (v < -0.04).mean()))
# sim: student error vs truth; flat moments = truth map range < 2 cm
rec, stu = Z["record"], Z["student"]
tree = cKDTree(rec["plan_xy"].reshape(-1, 2)); th = rec["plan_h"].ravel()
dist, idx = tree.query(stu["plan_xy"].reshape(-1, 2), k=1, distance_upper_bound=0.05)
ok = np.isfinite(dist).reshape(len(stu["t"]), 187)
tru = np.where(ok, th[np.minimum(idx, len(th) - 1)].reshape(len(stu["t"]), 187), np.nan)
flat_s = np.where(ok.all(1) & (np.nanmax(tru, 1) - np.nanmin(tru, 1) < 0.02))[0]
print("sim: %d student steps, %d on flat true ground" % (len(stu["t"]), len(flat_s)))
err = stu["plan_h"][flat_s] - tru[flat_s]
print("sim student map error on flat ground (student - truth):"); bands(err - np.median(err, 1, keepdims=True), "sim")
# real: walking rows outside the 4x4 window; deviation from own floor
rows = np.where((np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5) & (np.arange(len(t)) >= 4))[0]
win = (t > 1165) & (t < 1195)
rr = rows[~win[rows]][::5]
print("real map, walking rows outside the 4x4 window (%d), deviation from the map's own floor:" % len(rr)); bands(rel(P[rr]), "real")
print("sim student map on flat ground, deviation from own floor:"); bands(rel(stu["plan_h"][flat_s]), "sim")
# planner on real proprio with swapped maps
k = min(len(rr), len(flat_s)); rs = rr[:k]; sel = np.random.default_rng(0).choice(flat_s, k, replace=False)
f = np.median(P[rs], 1, keepdims=True)
res = {}
for nm, M in (("real map", P[rs]), ("sim student map", rel(stu["plan_h"][sel]) + f), ("sim true map", rel(tru[sel]) + f), ("flat", np.broadcast_to(f, P[rs].shape))):
    g, o = replay.run(rs, M); res[nm] = replay.metrics(g, o)
    print("planner (real proprio/goal, %d rows) %-16s reach p50 %.2f m  p90 %.2f  step p50 %.2f m" % (k, nm, np.nanmedian(res[nm][:, 0]), np.nanpercentile(res[nm][:, 0], 90), np.nanmedian(res[nm][:, 1])))
np.savez(O + "/compare.npz", rs=rs, sel=sel, **{k.replace(" ", "_"): v for k, v in res.items()})
