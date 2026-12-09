"""Replayed maps vs the logged ones (-2 deg) and per pitch: map tilt over x (cm/m, middle columns), share of ahead cells > +4 cm over the
map's own floor, and the planner's reach with the robot's real proprio / goal (walking rows of walk 1, nearest preceding frame)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load, replay
O = os.path.expanduser("~/acp_local/student_S/realdepth"); d = load.load(); t = d["t"]; P = d["plan"]
XS = -0.8 + 0.1 * np.arange(17)
rows = np.where((np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5) & (t > 1100) & (t < 1350))[0][::5]
A = np.vstack([XS, np.ones(17)]).T
def stats(M):
    g = M.reshape(-1, 17, 11); f = np.median(M, 1)[:, None, None]
    sl = np.linalg.lstsq(A, g[:, :, 2:9].mean(2).T, rcond=None)[0][0] * 100
    ah = (g[:, 12:17, 2:9] - f > 0.04).mean((1, 2)); return np.median(sl), 100 * np.mean(ah)
print("logged maps (robot, -2 deg): tilt p50 %.1f cm/m, ahead > +4 cm %.0f %%" % stats(P[rows]))
for p in ("-2.0", "+0.0", "+2.0", "+4.0", "+6.0"):
    z = np.load(O + "/student_replay_p%s.npz" % p); ft, fm = z["t"], z["plan"]
    k = np.clip(np.searchsorted(ft, t[rows]) - 1, 0, len(ft) - 1); M = fm[k]
    msg = ""
    if p == "-2.0": msg = " | vs logged: |diff| p50 %.1f cm p90 %.1f cm" % (100 * np.median(np.abs(M - P[rows])), 100 * np.percentile(np.abs(M - P[rows]), 90))
    g, o = replay.run(rows, M); m = replay.metrics(g, o)
    print("pitch %s deg: %d frames; tilt p50 %.1f cm/m, ahead > +4 cm %.0f %%; planner reach p50 %.2f m, step p50 %.2f m%s" % ((p, len(ft)) + stats(M) + (np.nanmedian(m[:, 0]), np.nanmedian(m[:, 1]), msg)))
g, o = replay.run(rows, P[rows]); m = replay.metrics(g, o); print("logged maps: planner reach p50 %.2f m, step p50 %.2f m (%d rows)" % (np.nanmedian(m[:, 0]), np.nanmedian(m[:, 1]), len(rows)))
f = np.median(P[rows], 1, keepdims=True); g, o = replay.run(rows, np.broadcast_to(f, P[rows].shape)); m = replay.metrics(g, o)
print("flat maps:   planner reach p50 %.2f m, step p50 %.2f m" % (np.nanmedian(m[:, 0]), np.nanmedian(m[:, 1])))
