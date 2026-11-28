"""The two print STLs as they sit on the bed, faces that need support in red (steeper than 45 deg, off the bed). -> print_preview.png"""
import math, os
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
HERE = os.path.dirname(os.path.abspath(__file__))
fig = plt.figure(figsize=(13, 5.5))
for i, (part, col) in enumerate((("body", "#f0a040"), ("jaw", "#4a90d9"))):
    m = trimesh.load(os.path.join(HERE, "waist_mount_%s_print.stl" % part)); m.apply_translation(-m.bounds[0] * [1, 1, 0] - [0, 0, 0])
    n = m.face_normals; c = m.triangles_center; z0 = m.bounds[0][2]
    bed = (n[:, 2] < -0.985) & (c[:, 2] < z0 + 0.2); sup = (n[:, 2] < -math.cos(math.radians(45))) & ~bed
    for k, (el, az) in enumerate(((25, -60), (-35, -60))):
        ax = fig.add_subplot(1, 4, 2 * i + k + 1, projection="3d")
        cols = np.where(sup[:, None], np.array([[0.85, 0.1, 0.1, 1]]), np.array([matplotlib.colors.to_rgba(col)]))
        light = 0.55 + 0.45 * np.clip(n @ np.array([0.3, -0.4, 0.85]), 0, 1); cols[~sup, :3] *= light[~sup, None]
        ax.add_collection3d(Poly3DCollection(m.triangles, facecolors=cols, edgecolor="none"))
        b = m.bounds; r = (b[1] - b[0]).max() / 2; cc = b.mean(0)
        ax.set_xlim(cc[0] - r, cc[0] + r); ax.set_ylim(cc[1] - r, cc[1] + r); ax.set_zlim(0, 2 * r); ax.view_init(el, az)
        xx, yy = np.meshgrid([cc[0] - r, cc[0] + r], [cc[1] - r, cc[1] + r]); ax.plot_surface(xx, yy, 0 * xx, color="#bbb", alpha=0.35)
        ax.set_title("%s, %s\n%.1f cm2 on the bed, %.2f cm2 needs support (red)" % (part, "from above" if el > 0 else "from below the bed",
                     m.area_faces[bed].sum() / 100, m.area_faces[sup].sum() / 100), fontsize=9)
        ax.set_axis_off()
fig.suptitle("Waist mount print STLs as they sit on the bed (both upside down: the top face on the bed)", fontsize=11)
plt.tight_layout(); fig.savefig(os.path.join(HERE, "print_preview.png"), dpi=120); print("print_preview.png")
