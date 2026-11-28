"""Measure a known object from one real waist-camera depth frame (user, 2026-11-27: a 7 1/4 x 7 1/4 x 2 1/2 in box in front of a foot,
"tell me how the depth camera results are, once calibrated").

    python box_check.py CAPTURE_DIR [848x480|640x360]     -> numbers on stdout, CAPTURE_DIR/box_check.png

Floor plane fitted in the depth (RANSAC, deploy/hiking/tools/compare_mount.floor_fit); every point's height above it; a floor frame
(forward = the optical axis projected on the floor, left, up) with its origin under the lens. Raised regions (3-30 cm) are split into
connected blobs; the feet touch the bottom image edge, the box does not. For the box: top height (median of its top face), footprint
along forward / sideways (5th-95th percentile of its top-face points), distance ahead of the lens. A top-down height map at 2 cm
cells (what a height-map student is asked to produce) is drawn beside the colour and depth images."""
import math, os, sys
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "deploy", "hiking", "tools")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "deploy", "hiking"))
import compare_mount as C  # noqa: E402

cap = sys.argv[1]; size = sys.argv[2] if len(sys.argv) > 2 else "848x480"; W_, H_ = map(int, size.split("x"))
z = np.fromfile(os.path.join(cap, "depth%s.raw" % size), np.uint16).reshape(H_, W_).astype(float) / 1000.0
P = C.real_points(z)                                                  # camera frame points (x forward, y left, z up), H x W x 3
mask = (z > 0.3) & (z < 3.0); mask[int(0.6 * H_):] = False            # floor candidates: away from the feet at the bottom
n, h0, _ = C.floor_fit(P, mask)                                       # floor: n . p + h0 = 0 (n points up, towards the camera)
hgt = (P @ n + h0) * (z > 0)                                          # height above the floor
cam_h = h0                                                            # the lens is at p = 0: its height
fwd = np.array([1.0, 0, 0]) - n * n[0]; fwd /= np.linalg.norm(fwd); left = np.cross(n, fwd)
X, Y = P @ fwd, P @ left                                              # floor-frame coordinates (from under the lens)

# raised blobs
from scipy import ndimage
raised = (z > 0) & (hgt > 0.03) & (hgt < 0.30)
lab, nl = ndimage.label(raised)
blobs = []
for k in range(1, nl + 1):
    m = lab == k
    if m.sum() < 150: continue
    rows = np.where(m.any(1))[0]
    # a foot / leg: reaches the lowest rows that have depth (the very bottom rows are often empty near the feet)
    blobs.append(dict(k=k, n=int(m.sum()), touches_bottom=bool(rows.max() >= np.where((z > 0).any(1))[0].max() - 15), x=float(np.median(X[m])), y=float(np.median(Y[m]))))
box = [b for b in blobs if not b["touches_bottom"]]
print("camera height above the floor (depth floor fit): %.3f m; tilt of the optical axis below horizontal: %.1f deg" % (cam_h, math.degrees(math.asin(abs(n[0])))))
print("raised blobs:", [(b["n"], "foot/leg" if b["touches_bottom"] else "object", round(b["x"], 2), round(b["y"], 2)) for b in blobs])
res = {}
if box:
    b = max(box, key=lambda e: e["n"]); m = lab == b["k"]
    hb = hgt[m]; top = m & (hgt > np.percentile(hb, 60) - 0.01)              # the top face: the upper part of the blob
    th = float(np.median(hgt[top])); xs, ys = X[top], Y[top]
    L = float(np.percentile(xs, 95) - np.percentile(xs, 5)); Wd = float(np.percentile(ys, 95) - np.percentile(ys, 5))
    res = dict(height=th, along=L, across=Wd, ahead_near=float(np.percentile(X[m], 3)), ahead_far=float(np.percentile(X[m], 97)), side=float(np.median(Y[m])))
    print("box: top %.1f cm above the floor; top face %.1f x %.1f cm along x across (5-95 %% of its points). Box 18.4 x 18.4 x 6.35 cm: flat = 6.35 tall, on edge = 18.4 tall with a 18.4 x 6.35 top;"
          " from %.2f to %.2f m ahead of the lens, centre %.2f m %s" % (100 * th, 100 * L, 100 * Wd, res["ahead_near"], res["ahead_far"], abs(res["side"]), "left" if res["side"] > 0 else "right"))
# pictures
rgb = None
cf = os.path.join(cap, "color640x480.yuyv")
if os.path.exists(cf):
    raw = np.fromfile(cf, np.uint8).reshape(480, 640, 2); Yc = raw[:, :, 0].astype(float)
    U = np.repeat(raw[:, 0::2, 1], 2, 1).astype(float) - 128; V = np.repeat(raw[:, 1::2, 1], 2, 1).astype(float) - 128
    rgb = np.stack([Yc + 1.402 * V, Yc - 0.344 * U - 0.714 * V, Yc + 1.772 * U], -1).clip(0, 255).astype(np.uint8)
fig, axs = plt.subplots(1, 3, figsize=(20, 6))
if rgb is not None: axs[0].imshow(rgb)
axs[0].set_title("real colour"); axs[0].axis("off")
im = axs[1].imshow(np.where(z > 0, hgt * 100, np.nan), cmap="turbo", vmin=-2, vmax=12); axs[1].set_title("height above the floor from the depth (cm)"); axs[1].axis("off")
plt.colorbar(im, ax=axs[1], fraction=0.03)
cell = 0.02; ok = (z > 0) & (X > 0) & (X < 1.6) & (np.abs(Y) < 0.8)
gi, gj = ((X[ok]) / cell).astype(int), ((Y[ok] + 0.8) / cell).astype(int); G = np.full((80, 80), np.nan)
np.fmax.at(G, (gi, gj), hgt[ok])
im = axs[2].imshow(G * 100, origin="lower", extent=[-0.8, 0.8, 0, 1.6], cmap="turbo", vmin=-2, vmax=12); plt.colorbar(im, ax=axs[2], fraction=0.03)
axs[2].invert_xaxis()                                                   # robot's left (+y) on the left, as the camera sees it
axs[2].set_xlabel("sideways, m (robot's left to the left)"); axs[2].set_ylabel("ahead of the lens, m")
axs[2].set_title("top-down height map, 2 cm cells (cm); grey = not seen")
if res:
    axs[2].add_patch(plt.Rectangle((res["side"] - 0.092, (res["ahead_near"] + res["ahead_far"]) / 2 - 0.092), 0.184, 0.184, fill=False, ec="w", lw=1.5, ls="--"))
fig.suptitle("Waist camera, real depth: box 18.4 x 18.4 x 6.35 cm (here on its edge: 18.4 tall) in front of the right foot" + (" -> measured top %.1f cm, %.0f x %.0f cm" % (100 * res["height"], 100 * res["along"], 100 * res["across"]) if res else ""), fontsize=12)
plt.tight_layout(); plt.savefig(os.path.join(cap, "box_check.png"), dpi=90); print(os.path.join(cap, "box_check.png"))
