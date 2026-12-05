"""Review pictures of the waist mount (user, 2026-11-27: "show me better pics from various angles - including the fix on how the mount
fits better now on the robot holes compared to earlier. and also show the joint from the face where the m3 is inserted, and also the
body mount on how you made change to insert a m3 insert better now compared to earlier").

    X2_ASSETS=<robot_description> MUJOCO_GL=egl PYTHONPATH=<trimesh> python review_pics.py
-> review_views.png   on the robot's waist mesh (X2 model): four angles, the jaw face with the M3 x 8, the body flank with the insert
   review_fit.png     vertical sections through each finger in its pocket (ring scan): first print vs now
   review_m3.png      section at the clamp screw's height: insert, clearance hole, counterbore, screw; first print's holes beside it
First-print shapes are drawn from that version's dimensions (finger z 31.3-40.0; 2.5 mm self-tapping pilot at z 25.5, 3.4 mm hole)."""
import json, math, os
import numpy as np, trimesh, mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ.get("X2_ASSETS") or next(p for p in (os.path.join(HERE, "..", "..", "..", "third_party", "x2_robot_description"),   # config/x2p_paths.py order
     os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description")) if os.path.exists(os.path.join(p, "mjcf", "x2_ultra.xml")) or "gwbc-x2" in p)
S = json.load(open(os.path.join(HERE, "waist_mount_summary.json"))); C = S["clamp_screw"]; yb = S["flank_y_mm"]
OLD = dict(finger_z=(31.3, 40.0), pilot=(64.9, 25.5, 2.5, 6.5), clear_d=3.4)
BODY_C, JAW_C, INS_C, SCR_C = [0.93, 0.55, 0.18, 1], [0.22, 0.52, 0.88, 1], [0.80, 0.62, 0.20, 1], [0.12, 0.12, 0.14, 1]

# ---------------------------------------------------------------- 3D views on the robot
def scene(show_jaw=True, explode=0.0):
    spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 900, 700
    spec.visual.headlight.ambient = [0.22, 0.22, 0.22]; spec.visual.headlight.diffuse = [0.38, 0.38, 0.38]; spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.worldbody.add_light(pos=[0.5, -0.8, 2.2], dir=[-0.2, 0.35, -1], diffuse=[0.45, 0.45, 0.45], specular=[0.1, 0.1, 0.1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE: g.rgba = [1, 1, 1, 0]
    hide = ("torso", "shoulder", "elbow", "wrist", "hand", "head", "neck")          # out of the way: the waist ring and the mount alone
    for b in spec.bodies:
        if any(k in b.name for k in hide):
            for g in b.geoms: g.rgba = [1, 1, 1, 0]
    wb = spec.body("waist_yaw_link")
    items = [("body", "waist_mount_body_robot_frame.stl", BODY_C, 0.0), ("cam", "d435_envelope_robot_frame.stl", [0.55, 0.56, 0.6, 0.55], 0.0)]
    if show_jaw: items.append(("jaw", "waist_mount_jaw_robot_frame.stl", JAW_C, -explode))
    for nm, f, col, dy in items:
        spec.add_mesh(name="m_" + nm, file=os.path.join(HERE, f), scale=[0.001] * 3)
        wb.add_geom(name="g_" + nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m_" + nm, rgba=col, pos=[0, dy, 0], contype=0, conaffinity=0)
    # brass insert in the body flank, and the M3 x 8 through the jaw (head in the counterbore)
    q_y = [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0]                    # cylinder axis along y
    wb.add_geom(name="insert", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0023, 0.00285], pos=[C["x"] / 1000, (-yb + 2.85) / 1000, C["z"] / 1000], quat=q_y, rgba=INS_C, contype=0, conaffinity=0)
    if show_jaw:
        yh = (-yb - C["gap"] - C["under_head"]) / 1000 - explode
        wb.add_geom(name="shank", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0015, 0.004], pos=[C["x"] / 1000, yh + 0.004, C["z"] / 1000], quat=q_y, rgba=SCR_C, contype=0, conaffinity=0)
        wb.add_geom(name="head", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.00275, 0.0015], pos=[C["x"] / 1000, yh - 0.0015, C["z"] / 1000], quat=q_y, rgba=SCR_C, contype=0, conaffinity=0)
    m = spec.compile(); d = mujoco.MjData(m)
    src = open(os.path.join(HERE, "..", "chest_camera_mount", "build_mount.py")).read(); ns = {"np": np}
    exec(src[src.index("def stand(m, d):"):src.index("def body_points")], ns); ns["stand"](m, d); mujoco.mj_forward(m, d)
    return m, d

def shot(m, d, look_wy, dist, az, el):
    b = m.body("waist_yaw_link").id; p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ (np.array(look_wy) / 1000)
    r = mujoco.Renderer(m, 700, 900); c = mujoco.MjvCamera(); c.lookat[:] = p; c.distance, c.azimuth, c.elevation = dist, az, el
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; r.update_scene(d, camera=c, scene_option=opt); im = r.render().copy(); r.close(); return im

m1, d1 = scene(); m2, d2 = scene(show_jaw=False); m3, d3 = scene(explode=0.025)
views = [("On the robot: from the front left", shot(m1, d1, [75, 0, 30], 0.30, -140, -20)),
         ("From the front right", shot(m1, d1, [75, 0, 30], 0.30, 140, -20)),
         ("From the robot's right: the jaw face, M3 x 8 head in its counterbore", shot(m1, d1, [66, -32, 33], 0.10, 90, -5)),
         ("Jaw pulled off 25 mm (from the front right): its finger and the M3 x 8", shot(m3, d3, [62, -40, 32], 0.20, 125, -15)),
         ("Jaw off (from the robot's right): the body's flank with the brass M3 insert", shot(m2, d2, [64, -24, 34], 0.10, 90, -5)),
         ("Jaw face close-up from the right rear: the counterbore depth", shot(m1, d1, [64, -32, 34], 0.10, 55, -12))]
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
for ax, (t, im) in zip(axs.ravel(), views):
    ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
fig.suptitle("Waist camera mount on the X2's waist ring (robot mesh from the X2 model; orange body, blue jaw, grey camera, brass insert, black M3 x 8)", fontsize=12)
plt.tight_layout(); fig.savefig(os.path.join(HERE, "review_views.png"), dpi=100); plt.close(fig)

# ---------------------------------------------------------------- fit in the pockets: vertical sections through the fingers
M = np.load(os.path.join(HERE, "ring_map.npz")); Rm, angs, zs = M["R"], M["angs"], M["zs"]
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, (side, part, col) in zip(axs, ((+1, "body", BODY_C), (-1, "jaw", JAW_C))):
    th = math.radians(side * 27.5); radial = np.array([math.cos(th), math.sin(th), 0]); nrm = np.array([-math.sin(th), math.cos(th), 0])
    j = int(np.argmin(abs(angs - side * 27.5))); prof = Rm[:, j]; ok = np.isfinite(prof) & (zs > 18) & (zs < 50)
    ax.fill_betweenx(zs[ok], prof[ok] - 12, prof[ok], color="#555", label="waist ring wall (scan), the pocket is the notch")
    tm = trimesh.load(os.path.join(HERE, "waist_mount_%s_robot_frame.stl" % part)); sec = tm.section(plane_origin=[0, 0, 0], plane_normal=nrm)
    if sec is not None:
        for e in sec.discrete:
            rr, zz = e @ radial, e[:, 2]; keep = rr > 40
            if keep.any(): ax.fill(rr, zz, color=col, alpha=0.9, lw=0.8, ec="k")
    ax.add_patch(Rectangle((53.0, OLD["finger_z"][0]), 64.7 - 53.0, OLD["finger_z"][1] - OLD["finger_z"][0], fill=False, ls="--", lw=2, ec="#c00000", label="first print's finger (z 31.3-40.0)"))
    pz = zs[ok & (prof < 50)]; lo, hi = pz.min(), pz.max() + 0.5
    ax.annotate("", xy=(56, lo), xytext=(56, 30.3), arrowprops=dict(arrowstyle="<->", color="k")); ax.text(56.4, (lo + 30.3) / 2 - 0.3, "%.1f" % (30.3 - lo), fontsize=8)
    ax.annotate("", xy=(56, hi), xytext=(56, 42.2), arrowprops=dict(arrowstyle="<->", color="k")); ax.text(56.4, (hi + 42.2) / 2 - 0.3, "%.1f" % (hi - 42.2), fontsize=8)
    ax.text(40.5, 47, "first print: %.1f mm free below, %.1f above\nnow: %.1f below, %.1f above (scan cells 0.5 mm)" % (OLD["finger_z"][0] - lo, hi - OLD["finger_z"][1], 30.3 - lo, hi - 42.2), fontsize=9)
    ax.set_xlim(40, 82); ax.set_ylim(18, 50); ax.set_aspect("equal"); ax.set_xlabel("distance from the ring's axis, mm"); ax.set_ylabel("height, mm")
    ax.set_title("%s pocket: section through the %s finger (%+.1f deg)" % ("left" if side > 0 else "right", "body's" if side > 0 else "jaw's", side * 27.5), fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Fit in the vent pockets: the fingers now fill the pocket's height (filled) instead of rattling (dashed)", fontsize=12)
plt.tight_layout(); fig.savefig(os.path.join(HERE, "review_fit.png"), dpi=110); plt.close(fig)

# ---------------------------------------------------------------- the M3 joint, section at the screw's height
fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
ax = axs[1]
for part, col in (("body", BODY_C), ("jaw", JAW_C)):
    tm = trimesh.load(os.path.join(HERE, "waist_mount_%s_robot_frame.stl" % part)); sec = tm.section(plane_origin=[0, 0, C["z"]], plane_normal=[0, 0, 1])
    for e in sec.discrete: ax.fill(e[:, 1], e[:, 0], color=col, alpha=0.9, ec="k", lw=0.8)
ya = -yb + C["insert_depth"]; yj = -yb - C["gap"]; yh = yj - C["under_head"]
ax.add_patch(Rectangle((-yb, C["x"] - 2.3), C["insert_depth"] - 0.8, 4.6, color=INS_C, alpha=0.9, label="brass heat-set insert M3 x 5.7 x 4.6 in a 4.0 x 6.5 mm hole"))
ax.add_patch(Rectangle((yh, C["x"] - 1.5), 8.0, 3.0, color=SCR_C, alpha=0.85, label="M3 x 8 shank (reaches %.1f mm into the insert)" % (8 - C["under_head"] - C["gap"])))
ax.add_patch(Rectangle((yh - 3.0, C["x"] - 2.75), 3.0, 5.5, color="#444", alpha=0.85, label="M3 head in the 6.8 mm counterbore"))
ax.annotate("right camera screw's hole", xy=(-18, 79.2), xytext=(-8, 76), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.annotate("1.2 mm clamping gap", xy=(-yb - 0.6, C["x"] + 6), xytext=(-yb + 6, C["x"] + 12), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.annotate("3.0 mm of jaw under the head", xy=(yj - 1.5, C["x"] - 3.5), xytext=(yj - 14, C["x"] - 12), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.set_xlim(-45, -5); ax.set_ylim(50, 80); ax.invert_xaxis(); ax.set_aspect("equal"); ax.set_xlabel("y, mm (robot's right to the right)"); ax.set_ylabel("x forward, mm")
ax.set_title("NOW: section at the screw (z %.0f mm)" % C["z"], fontsize=10); ax.legend(fontsize=7.5, loc="lower left")
ax = axs[0]
ax.add_patch(Rectangle((-yb, 50), yb - 5, 30, color=BODY_C, alpha=0.35)); ax.add_patch(Rectangle((-45, 50), 45 - yb - 1.2, 30, color=JAW_C, alpha=0.35))
px, pz, pd, pl = OLD["pilot"]
ax.add_patch(Rectangle((-yb, px - pd / 2), pl, pd, fill=False, ec="#c00000", lw=2, ls="--", label="first print: 2.5 mm self-tapping pilot, 6.5 mm deep (strips with repeated use)"))
ax.add_patch(Rectangle((-yb - 1.2 - 9.0, px - OLD["clear_d"] / 2), 9.0, OLD["clear_d"], fill=False, ec="#c00000", lw=2, ls=":", label="first print: 3.4 mm hole through 9 mm of jaw (printed too tight for M3; needed M3 x 16)"))
ax.text(-10, 77, "body", fontsize=9); ax.text(-40, 77, "jaw", fontsize=9)
ax.set_xlim(-45, -5); ax.set_ylim(50, 80); ax.invert_xaxis(); ax.set_aspect("equal"); ax.set_xlabel("y, mm"); ax.set_ylabel("x forward, mm")
ax.set_title("FIRST PRINT (schematic from its dimensions): at z %.1f mm" % pz, fontsize=10); ax.legend(fontsize=7.5, loc="lower left")
fig.suptitle("The jaw's M3 joint: first print vs now (M3 x 8 into a heat-set insert, for taking the mount off and on many times)", fontsize=12)
plt.tight_layout(); fig.savefig(os.path.join(HERE, "review_m3.png"), dpi=110); plt.close(fig)
print("review_views.png review_fit.png review_m3.png")
