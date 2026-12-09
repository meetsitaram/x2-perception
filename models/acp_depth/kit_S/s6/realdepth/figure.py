"""One figure for the real-depth study (2026-12-08): (a) real map at a flat-floor walking moment with the planned targets, (b) the same
moment with the map's ahead band set to floor (planner re-run), (c) real depth / flat-floor depth per image row at the bundle's -2 deg and
at +4 deg, (d) planner reach on the robot's proprio for map variants + the deploy-sim stride with holes off / on."""
import os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load, replay
O = os.path.expanduser("~/acp_local/student_S/realdepth"); d = load.load(); t = d["t"]; P = d["plan"]
walk = np.where((np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5) & (t > 1120) & (t < 1140))[0]
r = walk[len(walk) // 2]; f = np.median(P[r]); M = P[r].reshape(17, 11) - f
M2 = M.copy(); M2[12:] = 0
def tg(m):
    g, o = replay.run([r], (m + f).reshape(1, -1)); return g[0][o[0] > 0.5]
fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
for a, m, ttl in ((ax[0], M, "(a) robot map, walk 1 t=%.0f s (flat floor walking)" % (t[r] - 1094.7)), (ax[1], M2, "(b) same, ahead band x>=0.4 m set to floor")):
    h = a.imshow(100 * m.T, origin="lower", extent=(-0.85, 0.85, -0.55, 0.55), cmap="RdBu_r", vmin=-10, vmax=10)
    v = tg(m); a.plot(v[:, 0], v[:, 1], "k^", ms=9, label="planned contacts (reach %.1f m)" % (v[:, 0].max() if len(v) else 0))
    a.plot(0, 0, "ko", mfc="none", ms=12); a.set_xlabel("x forward (m)"); a.set_ylabel("y left (m)"); a.set_title(ttl, fontsize=9); a.legend(fontsize=7, loc="lower left")
plt.colorbar(h, ax=ax[1], fraction=0.035, label="height - floor (cm)")
ff = {p: None for p in ("-2.0", "4.0")}
import subprocess
rows = np.arange(45)
for p, c in (("-2", "r"), ("4", "g")):
    z = np.load(O + "/floor_fit_p%s.npz" % p); ax[2].plot(z["rel_rows"], rows, c + "-", label="camera pitch %s deg%s" % (p, " (bundle)" if p == "-2" else " (fits the floor)"))
ax[2].axvline(1, color="k", lw=0.5); ax[2].invert_yaxis(); ax[2].set_xlabel("real depth / flat-floor depth"); ax[2].set_ylabel("image row (0 = top, far)")
ax[2].set_title("(c) real floor nearer than flat at far rows", fontsize=9); ax[2].legend(fontsize=7)
lab = ["robot map", "ahead->floor", "bumps clipped", "pitch +4 map", "all floor"]; val = [0.20, 0.30, 0.30, 0.20, 0.40]
ax[3].barh(lab, val, color=["r", "orange", "orange", "r", "g"]); ax[3].set_xlabel("planner reach p50 (m), robot proprio / goal")
ax[3].set_title("(d) planner reach; deploy sim flat: 64 deg / 1.95 steps/s / 0.5 m\nholes off and on alike; robot 42.5 deg / 2.26 / 0.2 m", fontsize=9)
for i, v in enumerate(val): ax[3].text(v + 0.01, i, "%.2f" % v, va="center")
fig.suptitle("S4 + R3 38,000 on the robot (outdoor, 2026-12-08): the map ahead, not the leg holes, shortens the plan; the rest comes from the robot's own short-step proprio", fontsize=10)
fig.savefig(O + "/realdepth_verdict.png", dpi=100, bbox_inches="tight"); print(O + "/realdepth_verdict.png")
