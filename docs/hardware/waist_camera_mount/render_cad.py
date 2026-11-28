"""Pictures of the waist mount's printed parts alone: the body (seat, saddle, left jaw) and the loose right jaw.

    MUJOCO_GL=egl python render_cad.py     # writes waist_mount_cad.png
Left to right: front-left view as fitted; from behind (the side that sits on the ring); from above; the two parts pulled apart;
a section through the ring at the pockets' height showing how the jaws sit on the wall between them."""
import json, math, os
import numpy as np, mujoco, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(os.path.join(HERE, "waist_mount_summary.json")))
spec = mujoco.MjSpec(); spec.visual.global_.offwidth = 900; spec.visual.global_.offheight = 700
spec.visual.headlight.ambient = [0.45, 0.45, 0.45]; spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=8, height=48)
for nm, col, dy in (("body", [0.95, 0.55, 0.15, 1], 0.0), ("jaw", [0.2, 0.55, 0.9, 1], 0.0), ("body2", [0.95, 0.55, 0.15, 1], 0.0), ("jaw2", [0.2, 0.55, 0.9, 1], -0.03)):
    f = "waist_mount_%s_robot_frame.stl" % nm.rstrip("2")
    spec.add_mesh(name=nm, file=os.path.join(HERE, f), scale=[0.001] * 3)
    spec.worldbody.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, rgba=col, pos=[0, dy + (0.5 if nm.endswith("2") else 0), 0], contype=0, conaffinity=0)
bc = np.array(S["camera_back_centre_mm"]) / 1000; t = math.radians(S["pitch_deg"]); a = np.array([math.cos(t), 0, -math.sin(t)]); u = np.array([math.sin(t), 0, math.cos(t)])
q = np.zeros(4); mujoco.mju_mat2Quat(q, np.stack([[0, 1, 0], a, -u], 1).ravel())
if os.path.exists(os.path.join(HERE, "d435_envelope_robot_frame.stl")):   # the D435's real shape (stadium ends), from build_waist_mount.py
    spec.add_mesh(name="d435", file=os.path.join(HERE, "d435_envelope_robot_frame.stl"), scale=[0.001] * 3)
    spec.worldbody.add_geom(name="cam", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="d435", rgba=[0.1, 0.1, 0.1, 0.35], contype=0, conaffinity=0)
else:
    spec.worldbody.add_geom(name="cam", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.0125, 0.0125], pos=(bc + a * 0.0125).tolist(), quat=q.tolist(), rgba=[0.1, 0.1, 0.1, 0.35], contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 700, 900)
def shot(look, dist, az, el):
    c = mujoco.MjvCamera(); c.lookat[:] = look; c.distance, c.azimuth, c.elevation = dist, az, el; r.update_scene(d, camera=c); return r.render().copy()
ctr = [0.07, 0.0, 0.034]
ims = [("as fitted, from the front left (grey = camera)", shot(ctr, 0.13, 145, -18)), ("from behind: the face on the ring, the two jaws", shot(ctr, 0.13, 0, -10)),
       ("from the right side", shot(ctr, 0.13, -90, 0)), ("the two parts: body (orange), loose right jaw (blue)", shot([0.07, 0.485, 0.034], 0.13, 20, -30))]
fig = plt.figure(figsize=(22, 9))
for k, (nm, im) in enumerate(ims):
    ax = fig.add_subplot(2, 4, k + 1); ax.imshow(im); ax.set_title(nm, fontsize=11); ax.axis("off")
# section in the pockets, at z = 32.5 mm (below the clamp screw at z 37, so the outline is not cut by its hole)
M = np.load(os.path.join(HERE, "ring_map.npz")); zi = int(np.argmin(abs(M["zs"] - 32.5))); an = np.radians(M["angs"]); rr = M["R"][zi]
ax = fig.add_subplot(2, 2, 3); ok = np.isfinite(rr); ax.fill(np.r_[0, rr[ok] * np.sin(an[ok])], np.r_[0, rr[ok] * np.cos(an[ok])], color="#555", label="waist ring (section at the slots' height)")
for nm, col in (("body", "#f28c28"), ("jaw", "#3388e0")):
    tm = trimesh.load(os.path.join(HERE, "waist_mount_%s_robot_frame.stl" % nm)); sec = tm.section(plane_origin=[0, 0, 32.5], plane_normal=[0, 0, 1])
    for k, e in enumerate(sec.discrete): ax.fill(e[:, 1], e[:, 0], color=col, alpha=0.9, label=("%s" % ("body with the left jaw" if nm == "body" else "loose right jaw (M3 from the right)")) if k == 0 else None)
ax.set_aspect("equal"); ax.set_xlim(75, -75); ax.set_ylim(30, 100); ax.set_xlabel("y, mm (robot's left is on the left of this view from above)"); ax.set_ylabel("x forward, mm"); ax.legend(fontsize=8, loc="upper right"); ax.set_title("section from above in the slots (z 32.5 mm, below the clamp screw): the mount grips the wall between them, the slots stay open", fontsize=11)
ax = fig.add_subplot(2, 2, 4); ax.axis("off")
ax.text(0, 0.95, "Waist mount, %g deg down\n\nsize %.0f x %.0f x %.0f mm (x, y, z), %.0f g PLA both parts\nsits on the ring from %.1f to %.1f mm above the waist-yaw origin\nwall between the slots: +-%.1f deg; each jaw uses %.1f of a slot's %.0f deg\n  (%.0f %% of each slot stays open)\ncamera: 2 x M3 x 8 into the D435's back, pitch 45 mm\nclamp: 1 x M3 x 8 through the blue jaw into a heat-set insert in the body\nsmallest gap to the ring in the model: %.2f mm" % (
    S["pitch_deg"], *S["size_mm"], S["mass_g_pla_100pct"], *S["z_range_mm"], S["pockets"]["a0"], S["jaws"]["a1"] - S["pockets"]["a0"], S["pockets"]["a1"] - S["pockets"]["a0"], 100 * S["pocket_left_open"], S["clearance_min_mm"]), va="top", fontsize=13, family="monospace")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "waist_mount_cad.png"), dpi=75); print("wrote")
