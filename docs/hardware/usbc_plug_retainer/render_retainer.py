"""Pictures of the retainer: alone, and with a dummy D435 end, a plug body (10 x 6.5 x 18 mm) and the zip tie."""
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
r = trimesh.load("usbc_retainer_camera_frame.stl")
cam = trimesh.creation.box([25, 25, 20]); cam.apply_translation([0, -12.5 + 3.0, -10])   # end face at z=0, port 3 mm below the back edge
plug = trimesh.creation.box([10, 6.5, 18]); plug.apply_translation([0, 0, 9 + 0.3])
cable = trimesh.creation.cylinder(2.2, 14); cable.apply_translation([0, 0, 18 + 7])
tie = trimesh.creation.annulus(3.4, 4.4, 2.6); tie.apply_scale([1.25, 1.0, 1]); tie.apply_translation([0, -1.4, 19.3])
def draw(ax, m, c, a=1.0):
    ax.add_collection3d(Poly3DCollection(m.vertices[m.faces], facecolor=c, edgecolor=(0, 0, 0, 0.08), linewidths=0.2, alpha=a))
fig = plt.figure(figsize=(14, 5))
for i, (title, parts, el, az) in enumerate([
        ("retainer (black) alone", [(r, "#333")], 25, -55),
        ("on the camera end: plug body in the U, zip tie around the cable neck", [(cam, "#cfcfcf", 0.5), (r, "#333"), (plug, "#5a5a5a"), (cable, "#aaa"), (tie, "#e08020")], 20, -60),
        ("from the side", [(cam, "#cfcfcf", 0.5), (r, "#333"), (plug, "#5a5a5a"), (cable, "#aaa"), (tie, "#e08020")], 0, -90)]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for pp in parts: draw(ax, *pp)
    ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_zlim(-5, 33); ax.set_box_aspect((30, 30, 38))
    ax.view_init(el, az); ax.set_title(title, fontsize=9); ax.set_xlabel("x"); ax.set_ylabel("y (up: mount seat)"); ax.set_zlabel("z: out of camera")
plt.tight_layout(); plt.savefig("usbc_retainer_view.png", dpi=110)
