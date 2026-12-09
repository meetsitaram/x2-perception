"""Which part of the real map shortens the plan? Planner (R3 38,000) on the robot's real proprio / goal (walk 1 walking rows) with the logged
map edited: one x band set to the floor, bumps clipped, dips filled. Reach = max forward x of occupied targets."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load, replay
d = load.load(); t = d["t"]; P = d["plan"]
rows = np.where((np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5) & (t > 1100) & (t < 1350))[0][::5]
M0 = P[rows].reshape(-1, 17, 11); f = np.median(P[rows], 1)[:, None, None]
def band(sl):
    M = M0.copy(); M[:, sl] = np.broadcast_to(f, M[:, sl].shape); return M
V = {"logged": M0, "behind x<0 -> floor": band(slice(0, 8)), "near x 0..0.3 -> floor": band(slice(8, 12)), "ahead x 0.4..0.8 -> floor": band(slice(12, 17)),
     "all except behind -> floor": band(slice(8, 17)), "bumps clipped at floor+3 cm": np.minimum(M0, f + 0.03), "dips filled at floor-3 cm": np.maximum(M0, f - 0.03),
     "both clipped +-3 cm": np.clip(M0, f - 0.03, f + 0.03), "all floor": np.broadcast_to(f, M0.shape)}
for k, M in V.items():
    g, o = replay.run(rows, M.reshape(len(rows), -1)); m = replay.metrics(g, o)
    print("%-28s reach p50 %.2f m (p25 %.2f p75 %.2f), occupied p50 %.0f" % (k, np.nanmedian(m[:, 0]), np.nanpercentile(m[:, 0], 25), np.nanpercentile(m[:, 0], 75), np.median(m[:, 2])))
