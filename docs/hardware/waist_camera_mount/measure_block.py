"""Measure an object on the floor from the real waist-camera depth alone (user, 2026-11-27: "tell me how high the block is, how long
and wide it is as well ... from depth cam readings ... also how far it is from the feet toe tips").

    python measure_block.py CAPTURE_DIR [MIN_H_CM=1.5]   -> stdout, CAPTURE_DIR/measure_block.png

Depth: the per-pixel median of depth848x480_x10.raw (10 frames; zeros ignored), else depth848x480.raw. Floor: RANSAC plane
(compare_mount.floor_fit) on the upper 60 % of the image. Floor frame: forward = optical axis projected on the floor, left, up, origin
under the lens. Blobs of points MIN_H..40 cm above the floor; a blob reaching the lowest rows that have depth is a foot / leg.
Object: the largest other blob near the feet. Height: median height of its top face (points within 1 cm of its 90th percentile
height) above the floor. Length / width: its top-face points on their principal axes, 2-98 % extent (the camera loses edge pixels,
so expect up to ~1-2 cm short). Toe tips: the foremost points (98th percentile forward) of each foot blob. Floor noise: the spread
(std) of floor heights in a 30 x 30 cm patch beside the object."""
import math, os, sys
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "deploy", "hiking", "tools")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "deploy", "hiking"))
import compare_mount as C  # noqa: E402

cap = sys.argv[1]; MIN_H = (float(sys.argv[2]) if len(sys.argv) > 2 else 1.5) / 100
H_, W_ = 480, 640 + 208
f10 = os.path.join(cap, "depth848x480_x10.raw")
if os.path.exists(f10):
    st = np.fromfile(f10, np.uint16).reshape(-1, H_, W_).astype(float)
    st[st == 0] = np.nan; z = np.nan_to_num(np.nanmedian(st, 0)) / 1000.0; nfr = st.shape[0]
elif os.path.exists(os.path.join(cap, "depth848x480.raw")):
    z = np.fromfile(os.path.join(cap, "depth848x480.raw"), np.uint16).reshape(H_, W_).astype(float) / 1000.0; nfr = 1
else:                                                                  # older captures (the chest camera's): one 640 x 360 frame, same view
    H_, W_ = 360, 640
    z = np.fromfile(os.path.join(cap, "depth640x360.raw"), np.uint16).reshape(H_, W_).astype(float) / 1000.0; nfr = 1
P = C.real_points(z)
mask = (z > 0.3) & (z < 3.0); mask[int(0.6 * H_):] = False
n, h0, _ = C.floor_fit(P, mask)
hgt = np.where(z > 0, P @ n + h0, np.nan)
fwd = np.array([1.0, 0, 0]) - n * n[0]; fwd /= np.linalg.norm(fwd); left = np.cross(n, fwd)
X, Y = P @ fwd, P @ left
low_row = np.where((z > 0).any(1))[0].max()
TALL = float(os.environ.get("TALL_CM", "12")) / 100                    # taller things (another box) are taken out first, with a margin
tall = ndimage.binary_dilation((z > 0) & (hgt > TALL), iterations=4)
raised = (z > 0) & (hgt > MIN_H) & (hgt < TALL) & ~tall
raised = ndimage.binary_opening(raised, iterations=1)
lab, nl = ndimage.label(raised)
feet, objs = [], []
for k in range(1, nl + 1):
    m = lab == k
    if m.sum() < 120: continue
    rows = np.where(m.any(1))[0]
    e = dict(m=m, n=int(m.sum()), x=float(np.median(X[m])), y=float(np.median(Y[m])))
    (feet if rows.max() >= low_row - 15 else objs).append(e)
print("frames %d; camera %.3f m above the floor, optical axis %.1f deg below horizontal" % (nfr, h0, math.degrees(math.asin(abs(n[0])))))
toes = []                                                             # per side: the foremost foot points (a foot shows as several pieces)
for sd, sg in (("left", 1), ("right", -1)):
    fm = np.zeros_like(z, bool)
    for f in feet:
        if sg * f["y"] > 0: fm |= f["m"]
    if fm.sum() < 50: continue
    xs = X[fm]; tip = float(np.percentile(xs, 98)); toes.append(dict(x=tip, y=float(np.median(Y[fm][xs > tip - 0.02])), side=sd))
toes.sort(key=lambda t: -t["y"])
print("toe tips (forward of the lens, sideways +left):", [(t["side"], round(t["x"], 3), round(t["y"], 3)) for t in toes])
objs = [o for o in objs if 0.0 < o["x"] < 1.0 and abs(o["y"]) < 0.5]
if not objs:
    print("no object found above %.1f cm" % (100 * MIN_H)); sys.exit(0)
o = max(objs, key=lambda e: e["n"]); m = o["m"]
hb = hgt[m]; top = m & (hgt > np.percentile(hb, 90) - 0.01)
th = float(np.median(hgt[top]))
Q = np.stack([X[top], Y[top]], 1); c0 = Q.mean(0); ev, evec = np.linalg.eigh(np.cov((Q - c0).T))
a1, a2 = evec[:, 1], evec[:, 0]                                   # long axis, short axis
s1, s2 = (Q - c0) @ a1, (Q - c0) @ a2
L = float(np.percentile(s1, 98) - np.percentile(s1, 2)); Wd = float(np.percentile(s2, 98) - np.percentile(s2, 2))
ang = math.degrees(math.atan2(a1[1], a1[0]))
near_x = float(np.percentile(X[top], 2)); far_x = float(np.percentile(X[top], 98))   # from the top face: stray edge pixels stretched the blob
side = "left" if o["y"] > 0 else "right"
# floor noise beside the object
pf = (z > 0) & (np.abs(X - (near_x + far_x) / 2) < 0.15) & (np.abs(Y - (o["y"] + (0.30 if o["y"] < 0 else -0.30))) < 0.15) & (np.abs(hgt) < 0.03)
noise = float(np.nanstd(hgt[pf])) if pf.sum() > 50 else float("nan")
print("object: top %.1f cm above the floor (top-face points %d); top face %.1f x %.1f cm (long axis %.0f deg from straight ahead);"
      " floor noise beside it %.1f mm (std)" % (100 * th, int(top.sum()), 100 * L, 100 * Wd, ang, 1000 * noise))
print("object from %.3f to %.3f m ahead of the lens, centre %.3f m %s" % (near_x, far_x, abs(o["y"]), side))
same = [t for t in toes if t["side"] == side] or toes
for t in toes:
    print("gap from the %s toe tip to the object's near edge (straight ahead): %.1f cm (toe at %.3f m, sideways %+.3f m)" % (t["side"], 100 * (near_x - t["x"]), t["x"], t["y"]))
# picture
fig, axs = plt.subplots(1, 2, figsize=(16, 6))
im = axs[0].imshow(hgt * 100, cmap="turbo", vmin=-1.5, vmax=max(4.0, 100 * th + 1)); plt.colorbar(im, ax=axs[0], fraction=0.03)
axs[0].contour(m, [0.5], colors="w", linewidths=1); [axs[0].contour(f["m"], [0.5], colors="k", linewidths=0.8) for f in feet]
axs[0].set_title("height above the floor (cm), median of %d frames; white = object, black = feet" % nfr); axs[0].axis("off")
ok = (z > 0) & (X > -0.1) & (X < 1.0) & (np.abs(Y) < 0.5); cell = 0.01
G = np.full((110, 100), np.nan); np.fmax.at(G, (((X[ok] + 0.1) / cell).astype(int), ((Y[ok] + 0.5) / cell).astype(int)), hgt[ok])
im = axs[1].imshow(G * 100, origin="lower", extent=[-0.5, 0.5, -0.1, 1.0], cmap="turbo", vmin=-1.5, vmax=max(4.0, 100 * th + 1)); axs[1].invert_xaxis()
plt.colorbar(im, ax=axs[1], fraction=0.03)
for t in toes: axs[1].plot(t["y"], t["x"], "w^", ms=9)
axs[1].axhline(near_x, color="w", ls=":", lw=1)
axs[1].set_xlabel("sideways, m (robot's left on the left)"); axs[1].set_ylabel("ahead of the lens, m")
axs[1].set_title("top-down, 1 cm cells: object %.1f cm high, %.1f x %.1f cm; toe tips = triangles" % (100 * th, 100 * L, 100 * Wd))
plt.tight_layout(); plt.savefig(os.path.join(cap, "measure_block.png"), dpi=90); print(os.path.join(cap, "measure_block.png"))
