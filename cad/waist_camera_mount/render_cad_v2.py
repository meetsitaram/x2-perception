"""Pictures of the v2 waist mount: the body (orange) and the two jaws (blue), assembled and exploded, a jaw close up (finger, fillet,
crush ribs), and a section through the vent windows with the ring.

    MUJOCO_GL=egl python render_cad_v2.py      # writes waist_mount_cad_v2.png
"""
import json, math, os
import numpy as np, mujoco, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(os.path.join(HERE, "waist_mount_summary_v2.json")))
W = math.radians(S["slot"]["wall_angle_deg"])
EX = 0.022                                                         # exploded: each jaw slid out along its wall and away from the body
spec = mujoco.MjSpec(); spec.visual.global_.offwidth = 900; spec.visual.global_.offheight = 700
spec.visual.headlight.ambient = [0.45, 0.45, 0.45]; spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=8, height=48)
for k in ("body", "jaw_left", "jaw_right"):
    spec.add_mesh(name=k, file=os.path.join(HERE, "waist_mount_%s_v2_robot_frame.stl" % k), scale=[0.001] * 3)
col = {"body": [0.95, 0.55, 0.15, 1], "jaw_left": [0.2, 0.55, 0.9, 1], "jaw_right": [0.2, 0.55, 0.9, 1]}
for k in ("body", "jaw_left", "jaw_right"):                         # assembled at the origin
    spec.worldbody.add_geom(name=k, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=k, rgba=col[k], contype=0, conaffinity=0)
for k in ("body", "jaw_left", "jaw_right"):                         # exploded copy at y + 0.5
    sg = 0 if k == "body" else (1 if k == "jaw_left" else -1)
    off = (np.array([math.cos(W), sg * math.sin(W), 0]) * EX * 0.8 + np.array([-math.sin(W), sg * math.cos(W), 0]) * EX * 0.6) if sg else np.zeros(3)
    spec.worldbody.add_geom(name=k + "_x", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=k, rgba=col[k], pos=(np.array([0, 0.5, 0]) + off).tolist(), contype=0, conaffinity=0)
spec.worldbody.add_geom(name="jaw_c", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="jaw_left", rgba=col["jaw_left"], pos=[0, 1.0, 0], contype=0, conaffinity=0)
if os.path.exists(os.path.join(HERE, "d435_envelope_robot_frame.stl")):
    spec.add_mesh(name="d435", file=os.path.join(HERE, "d435_envelope_robot_frame.stl"), scale=[0.001] * 3)
    spec.worldbody.add_geom(name="cam", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="d435", rgba=[0.1, 0.1, 0.1, 0.35], contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 700, 900)
def shot(look, dist, az, el):
    c = mujoco.MjvCamera(); c.lookat[:] = look; c.distance, c.azimuth, c.elevation = dist, az, el; r.update_scene(d, camera=c); return r.render().copy()
ctr = [0.068, 0.0, 0.034]; ex = [0.068, 0.5, 0.034]
jc = (np.array([63.0 * math.cos(W), 63.0 * math.sin(W), 36.0]) / 1000 + [0, 1.0, 0]).tolist()          # the left jaw copy at y + 1.0
az_side = math.degrees(math.atan2(-math.cos(W), math.sin(W)))                                            # looking along -n: at its outer face
ims = [("assembled, front left (grey = camera)", shot(ctr, 0.16, 145, -18)), ("assembled, from behind: the face on the ring, both fingers", shot(ctr, 0.16, 0, -12)),
       ("exploded: body, left and right jaws slid out along the vent walls", shot(ex, 0.19, 150, -35))]
ims += [("left jaw close up, from behind (from inside the ring): the tooth", shot(jc, 0.085, 0, -8)),
        ("left jaw close up, from the side: tooth length into the vent", shot(jc, 0.085, az_side, 5))]
fig = plt.figure(figsize=(24, 14))
for k, (nm, im) in enumerate(ims):
    ax = fig.add_subplot(3, 4, k + 1 if k < 3 else k + 2); ax.imshow(im); ax.set_title(nm, fontsize=11); ax.axis("off")
# the finger's cross-section (across the insertion direction, at the skin) in the window, right side (the tighter one)
ax = fig.add_subplot(3, 4, 4); jr = trimesh.load(os.path.join(HERE, "waist_mount_jaw_right_v2_robot_frame.stl"))
e_r = np.array([math.cos(W), -math.sin(W), 0.0]); n_r = np.array([-math.sin(W), -math.cos(W), 0.0])
sec = jr.section(plane_origin=(e_r * 60.3).tolist(), plane_normal=e_r.tolist())
for j, lp in enumerate(sec.discrete):
    ax.fill(lp @ n_r, lp[:, 2], color="#3388e0", label="finger with crush ribs (section at r 60.3)" if j == 0 else None)
pr = np.array(S["exact_window"]["right"]["window_profile_t_zlo_zhi"])
ax.fill(np.r_[pr[:, 0], pr[::-1, 0]], np.r_[pr[:, 1], pr[::-1, 2]], facecolor="none", edgecolor="k", lw=1.5, label="vent window in the robot model (13.0 mm)")
ax.axvline(0, color="#555", lw=3, label="window's near wall"); ax.set_xlim(-1.5, S["finger"]["t"][1] + 2.0); ax.set_ylim(28.5, 43.7); ax.set_aspect("equal")
ax.set_xlabel("across the finger, mm from the wall"); ax.set_ylabel("z, mm"); ax.legend(fontsize=7, loc="center right")
ax.set_title("finger in the window: %.1f mm = SLOT_H - %.1f, ribs +%.2f" % (S["slot"]["finger_height"], S["slot"]["FIT"], S["finger"]["ribs"]["interference_per_side_mm"]), fontsize=11)
M = np.load(os.path.join(HERE, "ring_map.npz")); zc = 35.5; zi = int(np.argmin(abs(M["zs"] - zc))); an = np.radians(M["angs"]); rr = M["R"][zi]
ax = fig.add_subplot(3, 2, 5); ok = np.isfinite(rr); ax.fill(np.r_[0, rr[ok] * np.sin(an[ok])], np.r_[0, rr[ok] * np.cos(an[ok])], color="#555", label="waist ring (outer surface at z %.0f)" % zc)
for k, c_ in (("body", "#f28c28"), ("jaw_left", "#3388e0"), ("jaw_right", "#3388e0")):
    tm = trimesh.load(os.path.join(HERE, "waist_mount_%s_v2_robot_frame.stl" % k)); sec = tm.section(plane_origin=[0, 0, zc], plane_normal=[0, 0, 1])
    if sec is None: continue
    for j, e in enumerate(sec.discrete): ax.fill(e[:, 1], e[:, 0], color=c_, alpha=0.9, label=({"body": "body (camera seat + saddle)", "jaw_left": "jaws (2 x M3 x 8 each into inserts)"}.get(k)) if j == 0 else None)
ax.set_aspect("equal"); ax.set_xlim(75, -75); ax.set_ylim(30, 100); ax.set_xlabel("y, mm (robot's left on the left, seen from above)"); ax.set_ylabel("x forward, mm"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("section at z %.0f mm (window centre): fingers against the near walls, %.0f %% of each window open" % (zc, 100 * min(v["open_fraction"] for v in S["exact_window"].values() if "open_fraction" in v)), fontsize=11)
ax = fig.add_subplot(3, 4, 7); ax.axis("off"); st = S["strength"]; f = S["finger"]
ax.text(0, 0.97, ("Waist mount v2, %g deg down, camera pose unchanged\n(depth origin %s mm, v1 %s)\n\n"
                  "body %.1f cm3 + 2 jaws %.1f cm3 each, %.0f g PLA\n"
                  "finger %.2f x %.2f mm (v1 %.2f x %.2f), fillet %.1f mm\n"
                  "  section x%.1f, bending x%.1f (vertical) x%.1f (sideways)\n"
                  "finger height = SLOT_H - %.1f = %.1f mm (SLOT_H %.1f, measured)\n"
                  "crush ribs: %d per face, %.2f high, %.1f wide, +%.2f mm per side\n"
                  "screws: 2 x M3 x 8 camera; 4 x M3 x 8 jaws into 4 inserts") % (
    S["pitch_deg"], S["depth_origin_waist_yaw_mm"], S["pose_check"]["depth_origin_v1_summary_mm"],
    S["parts"]["body"]["volume_cm3"], S["parts"]["jaw_left"]["volume_cm3"], S["mass_g_pla_100pct"],
    f["width_mm"], S["slot"]["finger_height"], st["v1_root"]["width_mm"], st["v1_root"]["height_mm"], f["fillet"],
    st["ratio_area"], st["ratio_bending_vertical_load"], st["ratio_bending_sideways_load"],
    S["slot"]["FIT"], S["slot"]["finger_height"], S["slot"]["SLOT_H"], f["ribs"]["n_per_face"], f["ribs"]["height"], f["ribs"]["base"], f["ribs"]["interference_per_side_mm"]),
    va="top", fontsize=10, family="monospace")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "waist_mount_cad_v2.png"), dpi=75); print("wrote waist_mount_cad_v2.png")
