"""Fit on the robot: screw access, room for the USB-C plug, and clearance to the legs and arms in real motions (user, 2026-11-27:
"did you evaluate how the screws will go in, and also if there is space for the usb c wire end to go in?").

    X2_ASSETS=<dir with mjcf/ urdf/> PYTHONPATH=<trimesh> python eval_fit.py CLIPS.pkl [CLIPS.pkl ...]

1. Screw access (robot standing): a screwdriver (shaft radius 3 mm, 120 mm long) along each screw's axis from its head outward;
   rays on the shaft's outline report the first robot part or camera hit and how far from the head.
2. USB-C: a straight plug's overmould (12 x 7 mm, 30 mm long) plus a 40 mm cable-bend zone, out of each end of the camera (the
   port is on one end; both are checked).
3. Clearance in motion: per frame of the clips (every 4th), the distance from the mount parts, the camera and the plug zones to
   every leg and arm geom (mj_geomDistance; mesh geoms are their convex hulls, so the numbers are conservative).
"""
import json, math, os, sys
import numpy as np
import joblib
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ.get("X2_ASSETS") or next(p for p in (os.path.join(HERE, "..", "..", "..", "third_party", "x2_robot_description"),   # config/x2p_paths.py order
     os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description")) if os.path.exists(os.path.join(p, "mjcf", "x2_ultra.xml")) or "gwbc-x2" in p)
V2 = os.environ.get("WM_V2") == "1"                                         # v2 mount (2026-12-05): body + two jaws on 4 screws
S = json.load(open(os.path.join(HERE, "waist_mount_summary_v2.json" if V2 else "waist_mount_summary.json")))
src = open(os.path.join(HERE, "..", "chest_camera_mount", "build_mount.py")).read()
ns = {"np": np}; exec(src[src.index("def stand(m, d):"):src.index("def body_points")], ns); stand = ns["stand"]
a = np.array(S["camera_axis"]); t = math.radians(S["pitch_deg"]); u = np.array([math.sin(t), 0, math.cos(t)])
bc = np.array(S["camera_back_centre_mm"]) / 1000

spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
wb = spec.body("waist_yaw_link")
parts = {}
MESHES = ((("mount_body", "waist_mount_body_v2_robot_frame.stl"), ("mount_jaw", "waist_mount_jaw_left_v2_robot_frame.stl"), ("mount_jaw2", "waist_mount_jaw_right_v2_robot_frame.stl"))
          if V2 else (("mount_body", "waist_mount_body_robot_frame.stl"), ("mount_jaw", "waist_mount_jaw_robot_frame.stl"))) + (("camera", "d435_envelope_robot_frame.stl"),)
for nm, f in MESHES:
    spec.add_mesh(name=nm, file=os.path.join(HERE, f), scale=[0.001] * 3)
    wb.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, group=5, contype=0, conaffinity=0)
R_ = np.stack([np.array([0, 1.0, 0]), u, a], 1)                                # box axes: y (camera length), u (height), a (depth)
q_ = np.zeros(4); mujoco.mju_mat2Quat(q_, R_.ravel())
for s, end in ((1, "left"), (-1, "right")):
    for nm, L, off in (("usb_plug_" + end, 0.030, 0.0), ("usb_bend_" + end, 0.040, 0.030)):
        c = bc + a * 0.0125 + np.array([0, s * (0.045 + off + L / 2), 0])
        wb.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, 0.006 if "plug" in nm else 0.012, 0.0035 if "plug" in nm else 0.012],
                    pos=c.tolist(), quat=q_.tolist(), group=5, contype=0, conaffinity=0)
    # a right-angle plug: 12 mm out of the end, then the plug body and cable run back along -a (behind the camera, towards the robot)
    c = bc + a * 0.0125 + np.array([0, s * (0.045 + 0.006), 0])
    wb.add_geom(name="ra_plug_" + end, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.006, 0.0125], pos=c.tolist(), quat=q_.tolist(), group=5, contype=0, conaffinity=0)
    c = bc - a * 0.015 + np.array([0, s * (0.045 + 0.006), 0])
    wb.add_geom(name="ra_cable_" + end, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.006, 0.015], pos=c.tolist(), quat=q_.tolist(), group=5, contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m)
mine = [m.geom(n).id for n in ("mount_body", "mount_jaw") + (("mount_jaw2",) if V2 else ()) + ("camera", "usb_plug_left", "usb_bend_left", "usb_plug_right", "usb_bend_right",
                               "ra_plug_left", "ra_cable_left", "ra_plug_right", "ra_cable_right")]
limbs = [g for g in range(m.ngeom) if g not in mine and any(k in m.body(m.geom_bodyid[g]).name for k in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist", "hand"))
         and m.geom_group[g] in (0, 1, 2, 3)]
robot = [g for g in range(m.ngeom) if g not in mine and m.geom_group[g] in (0, 1, 2, 3)]
print("limb geoms", len(limbs))

# 1. screw access, standing
stand(m, d); mujoco.mj_forward(m, d)
Wp, WR = d.xpos[m.body("waist_yaw_link").id].copy(), d.xmat[m.body("waist_yaw_link").id].reshape(3, 3).copy()
W = lambda p: Wp + WR @ np.asarray(p)
grp = np.array([1, 1, 1, 1, 0, 1], np.uint8)                                 # robot groups 0-3 and the camera (5); not the mount parts themselves
gid = np.zeros(1, np.int32)
def driver(head, axis, label, skip):
    k = WR @ (np.asarray(axis) / np.linalg.norm(axis)); e1 = np.cross(k, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(k, e1)
    best = (np.inf, None)
    for r in (0.0, 0.003):
        for th in (np.linspace(0, 2 * math.pi, 8, endpoint=False) if r else [0.0]):
            o = W(head) + r * (math.cos(th) * e1 + math.sin(th) * e2)
            dist = mujoco.mj_ray(m, d, o, k, grp, 1, -1, gid)
            if dist >= 0 and gid[0] not in skip and dist < best[0]:
                best = (dist, m.geom(gid[0]).name or m.body(m.geom_bodyid[gid[0]]).name)
    return dict(screw=label, clear_mm=None if not np.isfinite(best[0]) else round(1000 * best[0], 1), first_hit=best[1])
skipm = set(mine[:3] if V2 else mine[:2])
acc = []
for i, p in enumerate(S["screw_holes_on_seat_mm"]):
    head = (np.array(p) - a * S["seat_floor_mm"]) / 1000                       # under-head face, the driver goes back along -a
    acc.append(driver(head - a * 0.0005, -a, "camera screw %d (from behind the seat)" % (i + 1), skipm))
if V2:
    for k, sc in enumerate(S["jaw_screws"]):
        out_ = -np.array(sc["axis_into_body"])
        acc.append(driver((np.array(sc["head_seat_point"]) + out_ * 0.5) / 1000, out_, "jaw screw %d (%s jaw, from the side)" % (k + 1, sc["side"]), skipm))
else:
  c = S["clamp_screw"]; yb = S["flank_y_mm"]
  acc.append(driver(np.array([c["x"], -yb - c["gap"] - c["under_head"] - 0.5, c["z"]]) / 1000, [0, -1, 0], "clamp screw (from the robot's right)", skipm))

# 2-3. motions
res = {g: (np.inf, None) for g in mine}; hitn = {g: 0 for g in mine}
per_limb = {}
fromto = np.zeros(6)
nf = 0
for f in sys.argv[1:]:
    clips = joblib.load(f)
    for name, cl in list(clips.items()):
        r, q, dof = np.asarray(cl["root_trans_offset"]), np.asarray(cl["root_rot"]), np.asarray(cl["dof"])
        for k in range(0, len(r), 4):
            d.qpos[:3] = r[k]; d.qpos[3:7] = [q[k, 3], q[k, 0], q[k, 1], q[k, 2]]; d.qpos[7:7 + dof.shape[1]] = dof[k]
            mujoco.mj_kinematics(m, d); nf += 1
            for g in mine:
                hit = False
                for h in limbs:
                    dist = mujoco.mj_geomDistance(m, d, g, h, 0.05, fromto)
                    if dist < res[g][0]:
                        res[g] = (dist, "%s @ %s %s f%d" % (m.body(m.geom_bodyid[h]).name, os.path.basename(f)[:22], name[:40], k))
                    key = (m.geom(g).name, m.body(m.geom_bodyid[h]).name)
                    if dist < per_limb.get(key, np.inf): per_limb[key] = dist
                    hit |= dist < 0.0
                hitn[g] += hit
out = dict(screw_access=acc, frames=nf, share_of_frames_touching={m.geom(g).name: round(hitn[g] / max(nf, 1), 4) for g in mine}, min_clearance_mm={m.geom(g).name: (round(1000 * v[0], 1), v[1]) for g, v in res.items()},
           closest_limbs={"%s - %s" % k: round(1000 * v, 1) for k, v in sorted(per_limb.items(), key=lambda e: e[1])[:12]})
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(HERE, "eval_fit_v2.json" if V2 else "eval_fit.json"), "w"), indent=1)
