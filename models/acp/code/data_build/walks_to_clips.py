"""Clean successful eval walks -> motion clips for terrain-park tools/pico/gen_stonefit.py (STONEFIT_TERRAIN=1): the user, 2026-11-27, "we can use our
latest model to climb stair and get more new motions". Takes the ladder trajectories written by the eval harness
(<routes>/ladder/<tp>/<course>/traj/<seed>.npz with results.json), keeps the trials that succeeded AND were clean (no stumble or
side-hit penalty), and writes a joblib pkl: name -> root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) MuJoCo order, fps 50.

    python walks_to_clips.py OUT.pkl ROUTES_DIR [ROUTES_DIR ...]
"""
import glob, json, os, sys
import numpy as np
import joblib

out, dirs = sys.argv[1], sys.argv[2:]
clips, n_all, n_ok = {}, 0, 0
for d in dirs:
    for res in sorted(glob.glob(os.path.join(d, "ladder", "*", "*", "results.json"))):
        course = os.path.basename(os.path.dirname(res))
        for r in json.load(open(res)):
            n_all += 1
            f = os.path.join(os.path.dirname(res), "traj", "%d.npz" % r["seed"])
            if not (r.get("success") and r.get("clean")) or not os.path.exists(f):
                continue
            q = np.load(f)["qpos"].astype(np.float32)
            if q.shape[1] != 38:
                continue
            clips["%s_s%d" % (course, r["seed"])] = dict(root_trans_offset=q[:, :3], root_rot=q[:, [4, 5, 6, 3]], dof=q[:, 7:], fps=50)
            n_ok += 1
joblib.dump(clips, out)
print("walks %d, clean successes kept %d -> %s" % (n_all, n_ok, out))
