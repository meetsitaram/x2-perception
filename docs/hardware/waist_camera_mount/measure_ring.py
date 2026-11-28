"""The waist ring's outer surface from the robot model: radius r(angle, z) of the waist_yaw_link visual mesh, ray cast in MuJoCo
towards the link's axis (waist_yaw_link frame: x forward, y left, z up; origin 67.1 mm above the pelvis origin).

    X2_ASSETS=<dir with mjcf/ and urdf/> python measure_ring.py      # writes ring_map.npz (angles 0.5 deg, z 0.5 mm) and prints the slots
"""
import os, numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ.get("X2_ASSETS", "assets/robot")
spec = mujoco.MjSpec.from_file(A + "/mjcf/x2_ultra.xml"); spec.meshdir = A + "/urdf/x2_ultra/meshes"
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
b = m.body("waist_yaw_link").id; o = d.xpos[b]
grp = np.zeros(6, np.uint8); grp[1] = 1; gid = np.zeros(1, np.int32)
angs = np.arange(-100, 100.25, 0.5); zs = np.arange(-2.0, 72.01, 0.5)
R = np.full((len(zs), len(angs)), np.nan, np.float32)
for i, z in enumerate(zs):
    for j, a in enumerate(np.radians(angs)):
        p0 = o + np.array([0.3 * np.cos(a), 0.3 * np.sin(a), z / 1000]); h = mujoco.mj_ray(m, d, p0, -np.array([np.cos(a), np.sin(a), 0.0]), grp, 1, -1, gid)
        if h >= 0 and m.geom_bodyid[gid[0]] == b: R[i, j] = (0.3 - h) * 1000
np.savez_compressed(os.path.join(HERE, "ring_map.npz"), R=R, angs=angs, zs=zs)
wall = np.nanmedian(R[(zs > 8) & (zs < 25)]); print("ring wall radius %.1f mm" % wall)
slot = R < wall - 5
for name, sel in (("left (+y)", angs > 0), ("right (-y)", angs < 0)):
    s = slot & sel[None, :] & ((zs > 20) & (zs < 46))[:, None]; zi, ai = np.where(s)
    print("slot %s: angle %.1f .. %.1f deg, z %.1f .. %.1f mm, floor radius %.1f mm (depth %.1f mm)" % (name, angs[ai].min(), angs[ai].max(), zs[zi].min(), zs[zi].max(), np.nanmedian(R[s]), wall - np.nanmedian(R[s])))
for z in (5, 15, 25, 28, 30, 35, 40, 42, 44, 46, 48, 50, 55, 60, 62, 64):
    i = int(np.argmin(abs(zs - z))); print("z %4.1f: r at 0 deg %.1f, at 35 deg %.1f, at 70 deg %.1f" % (z, R[i, np.argmin(abs(angs))], R[i, np.argmin(abs(angs - 35))], R[i, np.argmin(abs(angs - 70))]))
