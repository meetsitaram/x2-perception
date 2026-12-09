"""Is the real map tilted? Per map: mean height per grid row x (relative to the map median), and a least-squares slope over x
(cm per m) using the middle columns |y| <= 0.3 m. Time course over all walks: slope and the share of ahead cells > +4 cm."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load
d = load.load(); P = d["plan"].reshape(-1, 17, 11); t = d["t"]
XS = -0.8 + 0.1 * np.arange(17)
walk = np.where(np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5)[0]
stand = np.where(np.linalg.norm(d["goal"][:, :2], axis=1) < 0.05)[0]
def prof(rows):
    g = P[rows][:, :, 2:9] - np.median(P[rows].reshape(len(rows), -1), 1)[:, None, None]
    return np.median(g.mean(2), 0)
def slope(rows):
    g = P[rows][:, :, 2:9].mean(2); A = np.vstack([XS, np.ones(17)]).T
    return np.linalg.lstsq(A, g.T, rcond=None)[0][0] * 100
for nm, r in (("walking", walk), ("standing", stand)):
    print("%-8s rows %5d: height profile over x (cm, rel. median): %s" % (nm, len(r), " ".join("%+.0f" % (100 * v) for v in prof(r))))
    s = slope(r); print("          x-slope cm/m p10 %.1f p50 %.1f p90 %.1f" % tuple(np.percentile(s, [10, 50, 90])))
# time course: 10 s bins
s_all = slope(np.arange(len(t))); ah = (P[:, 12:17, 2:9] - np.median(P.reshape(len(t), -1), 1)[:, None, None] > 0.04).mean((1, 2))
for b in np.arange(t[0], t[-1], 20):
    m = (t >= b) & (t < b + 20)
    if m.sum() < 50: continue
    print("t %6.0f-%-6.0f walk %3.0f %%  slope p50 %5.1f cm/m  ahead>+4cm %3.0f %%" % (b, b + 20, 100 * np.isin(np.where(m)[0], walk).mean(), np.median(s_all[m]), 100 * np.median(ah[m])))
