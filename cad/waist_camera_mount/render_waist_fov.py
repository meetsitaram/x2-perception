"""The waist-ring camera mount on the X2 with the camera's field of view drawn, the pelvis mount's view beside it for comparison,
and the clearance of the camera and mount to the arms and legs over waist turns and leg lifts.

    X2_ASSETS=<dir with mjcf/ and urdf/> MUJOCO_GL=egl python render_waist_fov.py     # writes waist_fov_view.png
    WM_V2=1 ...                                                                         # the v2 mount: waist_fov_view_v2.png

Orange = the printed mount, black = the D435i, translucent blue = the depth camera's view (87 x 58 deg, to the floor, cut at 3 m),
red = the optical axis, yellow = the 1.6 x 1.0 m map ACP's planner reads, green = the tracker's 0.8 x 0.6 m map."""
import json, math, os
import numpy as np
import mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("X2_ASSETS", "assets/robot")
V2 = os.environ.get("WM_V2", "1") == "1"                                         # v2 mount (2026-12-05): body + two jaws
S = json.load(open(os.path.join(HERE, "waist_mount_summary_v2.json" if V2 else "waist_mount_summary.json")))
PITCH = S["pitch_deg"]; O = np.array(S["depth_origin_waist_yaw_mm"]) / 1000; BC = np.array(S["camera_back_centre_mm"]) / 1000
t = math.radians(PITCH); a = np.array([math.cos(t), 0, -math.sin(t)]); u = np.array([math.sin(t), 0, math.cos(t)]); ey = np.array([0.0, 1, 0])
HF, VF, FAR = 87.0, 58.0, 3.0

spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
spec.visual.global_.offwidth = 1400; spec.visual.global_.offheight = 1000
pb = spec.body("waist_yaw_link")
# v2: one geom per printed part (a mesh geom collides as its convex hull: one hull over both jaws would span the ring's inside)
MOUNT = ([("pmount", "waist_mount_body_v2_robot_frame.stl"), ("pmount_jl", "waist_mount_jaw_left_v2_robot_frame.stl"), ("pmount_jr", "waist_mount_jaw_right_v2_robot_frame.stl")]
         if V2 else [("pmount", "waist_mount_robot_frame.stl")])
for nm_, f_ in MOUNT:
    spec.add_mesh(name=nm_, file=os.path.join(HERE, f_), scale=[0.001] * 3)
    pb.add_geom(name=nm_, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm_, rgba=[0.95, 0.55, 0.15, 1], contype=0, conaffinity=0, group=2)
cc = BC + a * 0.0125
Mb = np.stack([ey, a, -u], 1); q = np.zeros(4); mujoco.mju_mat2Quat(q, Mb.ravel())
pb.add_geom(name="d435_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.0125, 0.0125], pos=cc.tolist(), quat=q.tolist(), rgba=[0.12, 0.12, 0.13, 1],
            contype=0, conaffinity=0, group=2)
pb.add_camera(name="d435", pos=O.tolist(), xyaxes=(-ey).tolist() + u.tolist(), fovy=VF)
spec.worldbody.add_light(pos=[0.6, 0.4, 2.5], dir=[-0.2, -0.15, -1], diffuse=[0.6, 0.6, 0.6])
m = spec.compile(); d = mujoco.MjData(m)


def stand(m, d):       # as render_pelvis_mount.py
    dp = {"hip_pitch": -0.136, "knee": 0.379, "ankle_pitch": -0.114, "shoulder_pitch": 0.2, "elbow": -0.6}
    for j in range(m.njnt):
        nm = m.joint(j).name
        for k, v in dp.items():
            if k + "_joint" in nm: d.qpos[m.jnt_qposadr[j]] = v
        if nm == "left_shoulder_roll_joint": d.qpos[m.jnt_qposadr[j]] = 0.2
        if nm == "right_shoulder_roll_joint": d.qpos[m.jnt_qposadr[j]] = -0.2
    mujoco.mj_forward(m, d); phi = 0.0
    for _ in range(6):
        Rf = d.xmat[m.body("left_ankle_roll_link").id].reshape(3, 3); phi -= np.arctan2(Rf[0, 2], Rf[2, 2])
        d.qpos[3:7] = [np.cos(phi / 2), 0.0, np.sin(phi / 2), 0.0]; mujoco.mj_forward(m, d)
    za = min(d.xpos[m.body(n).id][2] for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
    d.qpos[2] += 0.073 - za; mujoco.mj_forward(m, d)


stand(m, d); q0 = d.qpos.copy()
cid = m.camera("d435").id; o = d.cam_xpos[cid].copy(); Rc = d.cam_xmat[cid].reshape(3, 3)      # camera looks along -z of Rc
th, tv = math.tan(math.radians(HF / 2)), math.tan(math.radians(VF / 2))
ray = lambda sx, sy: Rc @ np.array([sx * th, sy * tv, -1.0])
def reach(v):          # where a view ray ends: on the floor, or at FAR along the optical axis
    v = v / np.linalg.norm(v); s = -o[2] / v[2] if v[2] < -1e-6 else 1e9
    return o + v * min(s, FAR / max(v @ (Rc @ np.array([0, 0, -1.0])), 1e-6))
corners = [reach(ray(sx, sy)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]              # bottom-left, bottom-right, top-right, top-left
edge = lambda p, q_, n=24: [reach(ray(*(np.array(p) + (np.array(q_) - np.array(p)) * k / n))) for k in range(n + 1)]
outline = edge((-1, -1), (1, -1)) + edge((1, -1), (1, 1)) + edge((1, 1), (-1, 1)) + edge((-1, 1), (-1, -1))
axis_end = reach(ray(0, 0))
near_x = min(c[0] for c in corners[:2]); far_x = max(p[0] for p in outline)
print("lens %.3f m above the floor; floor seen from %.2f m to %.2f m ahead of the lens; width %.2f m at the near edge, %.2f m at the axis (%.2f m ahead)" % (
    o[2], near_x - o[0], far_x - o[0], abs(corners[0][1] - corners[1][1]), 2 * th * np.linalg.norm(axis_end - o), axis_end[0] - o[0]))


def add(scn, typ, size, pos, mat, rgba):
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, typ, np.array(size, float), np.array(pos, float), np.array(mat, float).ravel(), np.array(rgba, np.float32)); return g
def line(scn, p, q_, w, rgba):
    g = add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], np.eye(3), rgba); mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.array(p, float), np.array(q_, float))
def tri(scn, p0, p1, p2, rgba):
    e1, e2 = p1 - p0, p2 - p0; n = np.cross(e1, e2); L = np.linalg.norm(n)
    if L < 1e-9: return
    g = add(scn, mujoco.mjtGeom.mjGEOM_TRIANGLE, [1, 1, 1], p0, np.stack([e1, e2, n / L], 1), rgba)


def decorate(scn):
    blue, edge_c = (0.2, 0.55, 1.0, 0.16), (0.1, 0.4, 0.95, 1.0)
    for k in range(len(outline) - 1):                       # the four faces of the view volume, as fans from the lens
        tri(scn, o, outline[k], outline[k + 1], blue); tri(scn, o, outline[k + 1], outline[k], blue)
    for c in corners: line(scn, o, c, 0.004, edge_c)
    for k in range(len(outline) - 1): line(scn, outline[k] + [0, 0, 0.004], outline[k + 1] + [0, 0, 0.004], 0.008, edge_c)
    line(scn, o, axis_end, 0.005, (0.95, 0.15, 0.1, 1.0))
    p = d.xpos[m.body("pelvis").id]                         # the planner's map: 1.6 m along x, 1.0 m across, centred on the pelvis
    R_ = [(p[0] + sx * 0.8, p[1] + sy * 0.5, 0.006) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for k in range(4): line(scn, R_[k], R_[(k + 1) % 4], 0.006, (0.95, 0.85, 0.1, 1.0))
    T_ = [(p[0] + x_, p[1] + y_, 0.008) for x_, y_ in ((-0.2, -0.3), (0.6, -0.3), (0.6, 0.3), (-0.2, 0.3))]      # the tracker's map: 0.8 x 0.6 m
    for k in range(4): line(scn, T_[k], T_[(k + 1) % 4], 0.006, (0.2, 0.9, 0.3, 1.0))


r = mujoco.Renderer(m, 1000, 1400); opt = mujoco.MjvOption(); opt.geomgroup[2] = 1; opt.geomgroup[3] = 0
def shot(look, dist, az, el, fov=True):
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r.update_scene(d, camera=cam, scene_option=opt)
    if fov: decorate(r.scene)
    return r.render().copy()
p = d.xpos[m.body("pelvis").id]
views = [("side", shot([p[0] + 0.55, p[1], 0.55], 2.5, 90, -6)), ("three-quarter front", shot([p[0] + 0.5, p[1], 0.4], 3.0, 135, -24)),
         ("from above", shot([p[0] + 0.55, p[1], 0.0], 3.4, 90, -89)), ("the mount and camera, close (slots stay open)", np.concatenate((shot(o + [0, 0, 0.02], 0.36, 180, 8, fov=False)[:, 250:950], shot(o + [-0.03, 0, 0.02], 0.36, 125, -25, fov=False)[:, 250:950]), 1))]
# clearance: camera body and mount against arm and leg collision geoms, over waist yaw, leg lifts and arm swing
mine = [m.geom("d435_body").id] + [m.geom(nm_).id for nm_, _ in MOUNT]; fromto = np.zeros(6)
others = [g for g in range(m.ngeom) if m.geom_contype[g] and any(k in m.body(m.geom_bodyid[g]).name for k in ("hip", "knee", "shoulder", "elbow", "wrist", "hand", "pelvis"))]
def setj(n, v): d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
worst = {}
for wy in (-0.6, -0.3, 0.0, 0.3, 0.6):
    for hp in (-1.9, -1.5, -1.0, -0.5, 0.0):
        for kn in (0.0, 1.0, 2.0):
            for sp in (-0.6, 0.2, 0.8):
                d.qpos[:] = q0; setj("waist_yaw_joint", wy)
                for side in ("left", "right"):
                    setj(side + "_hip_pitch_joint", hp); setj(side + "_knee_joint", kn); setj(side + "_shoulder_pitch_joint", sp)
                mujoco.mj_forward(m, d)
                for g in others:
                    for mg in mine:
                        dist = mujoco.mj_geomDistance(m, d, mg, g, 0.3, fromto); part = "legs" if any(k in m.body(m.geom_bodyid[g]).name for k in ("hip", "knee")) else ("pelvis" if "pelvis" in m.body(m.geom_bodyid[g]).name else "arms")
                        key = (part, "thigh raised over 57 deg" if hp < -1.0 else "normal walking range")
                        if dist < worst.get(key, (9, ""))[0]: worst[key] = (dist, "waist yaw %+.1f, hip pitch %.1f, knee %.1f, shoulder pitch %.1f" % (wy, hp, kn, sp))
for k, v in sorted(worst.items()): print("clearance to %-6s (%s): %.0f mm at %s" % (k[0], k[1], v[0] * 1000, v[1]))
d.qpos[:] = q0; mujoco.mj_forward(m, d)
clr = "\n".join("  %s, %s: %.0f mm" % (k[0], k[1], v[0] * 1000) for k, v in sorted(worst.items()))
rd = mujoco.Renderer(m, 360, 640); rd.enable_depth_rendering(); rd.update_scene(d, camera="d435", scene_option=opt); depth = rd.render().copy()
fig = plt.figure(figsize=(21, 12.5)); 
for k, (name, im) in enumerate(views):
    ax = fig.add_subplot(2, 3, k + 1 if k < 3 else 4); ax.imshow(im); ax.set_title(name, fontsize=15); ax.axis("off")
ax = fig.add_subplot(2, 3, 5); h = ax.imshow(np.clip(depth, 0, 3), cmap="viridis", vmin=0, vmax=3); ax.set_title("what the camera sees (depth, standing on flat floor)", fontsize=15); ax.axis("off"); fig.colorbar(h, ax=ax, fraction=0.03, label="m")
ax = fig.add_subplot(2, 3, 6); ax.axis("off")
down = math.degrees(math.asin(-(Rc @ np.array([0, 0, -1.0]))[2])); hu = o[2]
up_txt = "pelvis upright (axis %.0f deg down): floor from %.2f m to %.2f m ahead" % (PITCH, hu / math.tan(math.radians(min(PITCH + VF / 2, 89.9))), hu / math.tan(math.radians(PITCH - VF / 2)))
ax.text(0.0, 0.95, "Waist-ring camera (D435i depth), turns with the waist yaw\n\nmount: %.0f deg down; in this stance the\n  body leans back %.0f deg, so the axis is %.0f deg down\n%s\n\nlens %.2f m above the floor, %.0f x %.0f deg\nfloor seen from %.2f m to %.2f m ahead of the lens\nwidth on the floor: %.2f m at the near edge,\n  %.2f m where the axis meets the floor (%.2f m ahead)\n\nblue: field of view (cut at %.0f m)\nred: optical axis\nyellow: the 1.6 x 1.0 m map ACP's planner reads\n  (0.8 m ahead to 0.8 m behind the pelvis)\ngreen: the 0.8 x 0.6 m map the tracker reads\norange: printed mount (%.0f g PLA)\n\nnearest approach of camera / mount (sim):\n%s" % (
    PITCH, PITCH - down, down, up_txt, o[2], HF, VF, near_x - o[0], far_x - o[0], abs(corners[0][1] - corners[1][1]), 2 * th * np.linalg.norm(axis_end - o), axis_end[0] - o[0], FAR, S["mass_g_pla_100pct"], clr), va="top", fontsize=15, family="monospace")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "waist_fov_view_v2.png" if V2 else "waist_fov_view.png"), dpi=70); print("wrote", "waist_fov_view_v2.png" if V2 else "waist_fov_view.png")
