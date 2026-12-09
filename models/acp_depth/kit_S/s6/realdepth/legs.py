"""Own legs in the depth image: real robot (walk 1, 20261208 outdoor) vs the sim depth the student trained on (data_s5p episodes).
Per image row: share of invalid (0) pixels and of near pixels (0 < z < 0.55 m: shins / feet at the waist camera). One real frame next to
the sim frame with the closest proprioception (joint part of prop), same colour scale."""
import glob, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import load
D = os.path.expanduser("~/acp_robot_logs/20261208_S4_38000/video/run_20261209_015317/walk_t0001094.7")
SIM = "/tmp/claude-1000/-home-stickbot-projects-x2-perception/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/simdepth"
OUT = os.path.expanduser("~/acp_local/student_S/realdepth"); os.makedirs(OUT, exist_ok=True)
rz, rt = [], []
for f in sorted(glob.glob(D + "/depth_*.npz")):
    z = np.load(f); rz.append(z["d"]); rt.append(z["t"])
rz = np.concatenate(rz).astype(np.float32) / 1000.0; rt = np.concatenate(rt)
sz, sp = [], []
for f in sorted(glob.glob(SIM + "/*.npz")):
    z = np.load(f, allow_pickle=True); sz.append(z["depth"]); sp.append(z["prop"])
sz = np.concatenate(sz).astype(np.float32) / 1000.0; sp = np.concatenate(sp)
d = load.load()
def rows(a):
    inv = (a <= 0).mean((0, 2)); near = ((a > 0) & (a < 0.55)).mean((0, 2)); return inv, near
ri, rn = rows(rz); si, sn = rows(sz)
print("frames real %d, sim %d; depth range real p50 %.2f m, sim p50 %.2f m" % (len(rz), len(sz), np.median(rz[rz > 0]), np.median(sz[sz > 0])))
print("row (0 = top) : real invalid / near<0.55m  |  sim invalid / near")
for r in range(0, 45, 4):
    print("  %2d : %4.0f %% / %4.0f %%  |  %4.0f %% / %4.0f %%" % (r, 100 * ri[r], 100 * rn[r], 100 * si[r], 100 * sn[r]))
bot = slice(30, 45)
print("bottom third (rows 30-44): real invalid %.0f %%, near %.0f %%; sim invalid %.0f %%, near %.0f %%" % (
    100 * (rz[:, bot] <= 0).mean(), 100 * ((rz[:, bot] > 0) & (rz[:, bot] < 0.55)).mean(), 100 * (sz[:, bot] <= 0).mean(), 100 * ((sz[:, bot] > 0) & (sz[:, bot] < 0.55)).mean()))
# one frame pair: real frame at a walking moment, sim frame with the closest joint state (prop[:, 9:40]: assumed joint block; fallback all)
k = len(rz) // 3; i = np.argmin(np.abs(d["t"] - rt[k])); q = d["prop"][i]
j = np.argmin(np.linalg.norm(sp - q, axis=1))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, im, ttl in ((ax[0], rz[k], "real (walk 1, t %.1f s)" % (rt[k] - rt[0])), (ax[1], sz[j], "sim training frame, closest proprio")):
    h = a.imshow(np.where(im > 0, im, np.nan), vmin=0.2, vmax=3.0, cmap="viridis"); a.set_title(ttl); a.axis("off")
    a.imshow(np.where(im <= 0, 1.0, np.nan), cmap="Reds", vmin=0, vmax=1.5, alpha=0.9)
plt.colorbar(h, ax=ax[:2], fraction=0.02, label="depth m (red = invalid)")
ax[2].plot(100 * ri, np.arange(45), "r-", label="real invalid"); ax[2].plot(100 * rn, np.arange(45), "r--", label="real near < 0.55 m")
ax[2].plot(100 * si, np.arange(45), "b-", label="sim invalid"); ax[2].plot(100 * sn, np.arange(45), "b--", label="sim near < 0.55 m")
ax[2].invert_yaxis(); ax[2].set_xlabel("% of pixels in the row"); ax[2].set_ylabel("image row (0 = top)"); ax[2].legend(fontsize=7)
fig.savefig(OUT + "/legs_real_vs_sim.png", dpi=110, bbox_inches="tight"); print("figure", OUT + "/legs_real_vs_sim.png")
