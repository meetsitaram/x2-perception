"""Pico X2 takes (x2-pico-capture scripts/pico_mocap.py: t, q (31 joints by name), joint_names, root_pos, root_quat_wxyz, 50 Hz)
-> one joblib pkl in our clip format (name -> root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) in the order of the X2 MJCF
used by gen_stonefit.py, fps 50), for gen_stonefit.py (user, 2026-11-27: Pico takes mimicking stepping stones).

    python pico_takes_to_clips.py TAKES_DIR OUT.pkl
"""
import glob, os, sys
import numpy as np, joblib, mujoco

src, out = sys.argv[1], sys.argv[2]
RD = os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
spec = mujoco.MjSpec.from_file(os.path.join(RD, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(RD, "urdf", "x2_ultra", "meshes")
m = spec.compile(); JN = [m.joint(j).name for j in range(1, m.njnt)]
clips = {}
for f in sorted(glob.glob(os.path.join(src, "pico_*.npz"))):
    z = np.load(f, allow_pickle=True); names = [str(n) for n in z["joint_names"]]
    miss = [n for n in JN if n not in names]
    if miss:
        print("skip %s: joints missing %s" % (os.path.basename(f), miss[:4])); continue
    idx = [names.index(n) for n in JN]
    dt = float(np.median(np.diff(z["t"]))) if len(z["t"]) > 1 else 0.02
    if abs(dt - 0.02) > 0.002:
        print("skip %s: not 50 Hz (dt %.4f)" % (os.path.basename(f), dt)); continue
    q = z["root_quat_wxyz"]
    clips["pico_" + os.path.basename(f)[5:-4]] = dict(root_trans_offset=z["root_pos"].astype(np.float32), root_rot=q[:, [1, 2, 3, 0]].astype(np.float32),
                                                      dof=z["q"][:, idx].astype(np.float32), fps=50)
joblib.dump(clips, out); print("%d takes -> %s" % (len(clips), out))
