"""Flat-ground gait + arm measures for eval trajectories (qpos + load) and reference clips (root + dof).
usage: gait.py eval <routes_dir> <out.json> [max_routes]   |   gait.py clips <pkl> <out.json> [family]
"""
import sys, json, glob, pathlib, math
import numpy as np
REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eval"))
import strict_clean as SC
import mujoco

M = SC._model(); X = M["x"]; MD = X.model; D = mujoco.MjData(MD)
NAMES = list(X.joint_names)
JI = {n: i for i, n in enumerate(NAMES)}
SP = [JI[n] for n in NAMES if "shoulder_pitch" in n]
SR = [JI[n] for n in NAMES if "shoulder_roll" in n]
EL = [JI[n] for n in NAMES if "elbow" in n]
LSIDE = [("left" in NAMES[i]) for i in SR]


def fk(qpos):
    out = np.zeros((len(qpos), 2, 3))
    n = min(qpos.shape[1], MD.nq)
    for k, q in enumerate(qpos):
        D.qpos[:n] = q[:n]
        mujoco.mj_kinematics(MD, D)
        for f, b in enumerate(X.foot_ids):
            out[k, f] = D.xpos[b]
    return out


def yaw_of(qw):  # wxyz
    w, x, y, z = qw.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stances_from_load(load):
    res = []
    for f in (0, 1):
        runs, i = [], 0
        while i < len(load):
            if load[i, f] > SC.STANCE_OFF:
                j = i
                while j + 1 < len(load) and load[j + 1, f] > SC.STANCE_OFF:
                    j += 1
                if j - i + 1 >= SC.MIN_RUN and load[i:j + 1, f].max() > SC.STANCE_ON:
                    runs.append((i, j))
                i = j + 1
            else:
                i += 1
        res.append(runs)
    return res


def stances_from_kin(ank, fps):
    z = ank[..., 2]; v = np.zeros_like(z)
    v[1:] = np.linalg.norm(np.diff(ank[..., :2], axis=0), axis=-1) * fps
    res = []
    for f in (0, 1):
        zmin = np.percentile(z[:, f], 5)
        c = (z[:, f] < zmin + 0.02) & (v[:, f] < 0.25)
        runs, i = [], 0
        while i < len(c):
            if c[i]:
                j = i
                while j + 1 < len(c) and c[j + 1]:
                    j += 1
                if j - i + 1 >= 3:
                    runs.append((i, j))
                i = j + 1
            else:
                i += 1
        res.append(runs)
    return res


def steps_of(t, qpos, ank, runs, flat_ok=None):
    yaw = yaw_of(qpos[:, 3:7]); dof = qpos[:, 7:]
    tds = []
    for f in (0, 1):
        prev = None
        for (i, j) in runs[f]:
            if prev is not None and np.linalg.norm(ank[i, f, :2] - ank[prev[1], f, :2]) >= 0.03:
                tds.append((i, f, prev[1]))
            prev = (i, j) if prev is None or np.linalg.norm(ank[i, f, :2] - ank[prev[1], f, :2]) >= 0.03 else (prev[0], j)
    tds.sort()
    out = []
    for k in range(1, len(tds)):
        i, f, L = tds[k]; i0 = tds[k - 1][0]
        if tds[k - 1][1] == f:      # same foot twice: not an alternating step
            continue
        dt = t[i] - t[i0]
        if dt <= 0.15 or dt > 1.5:
            continue
        h = np.array([math.cos(yaw[i]), math.sin(yaw[i])])
        step_len = float((ank[i, f, :2] - ank[i, 1 - f, :2]) @ h)
        stride = float(np.linalg.norm(ank[i, f, :2] - ank[L, f, :2]))
        dyaw = abs((yaw[i] - yaw[i0] + math.pi) % (2 * math.pi) - math.pi)
        v = float(np.linalg.norm(qpos[i, :2] - qpos[i0, :2]) / dt)
        seg = slice(i0, i + 1)
        sp = dof[seg][:, SP]; sr = dof[seg][:, SR]
        rec = dict(T=dt, step=step_len, stride=stride, v=v, dyaw=dyaw, foot=f,
                   sp_range=float(np.mean(sp.max(0) - sp.min(0))), sp_mean=float(sp.mean()),
                   sr_out=float(np.mean([(sr[:, a] if LSIDE[a] else -sr[:, a]).mean() for a in range(len(SR))])),
                   el=float(dof[seg][:, EL].mean()))
        if flat_ok is not None:
            rec["flat"] = bool(flat_ok(ank[i0], ank[i], ank[L, f]))
        else:
            rec["flat"] = True
        out.append(rec)
    return out


def eval_routes(rdir, maxr):
    routes = sorted(glob.glob(str(pathlib.Path(rdir) / "ladder/tp/*")))
    if maxr:
        routes = routes[:: max(1, len(routes) // maxr)]
    allst = []
    for rd in routes:
        rd = pathlib.Path(rd)
        m = SC.NAME_RE.match(rd.name)
        if not m:
            continue
        ttype, tile, ri = m.group(1), m.group(2), int(m.group(3))
        try:
            course = SC._course(ttype, tile, ri); geo = SC.Geo(course, ttype)
        except Exception as e:
            print("skip", rd.name, e); continue
        lo, hi = geo.lo, geo.hi

        def box_d(p):
            if len(lo) == 0:
                return 9.0
            dx = np.maximum(np.maximum(lo[:, 0] - p[0], p[0] - hi[:, 0]), 0)
            dy = np.maximum(np.maximum(lo[:, 1] - p[1], p[1] - hi[:, 1]), 0)
            return float(np.hypot(dx, dy).min())

        def flat_ok(a0, a1, lft):
            pts = [a0[0], a0[1], a1[0], a1[1], lft]
            if min(box_d(p[:2]) for p in pts) < 0.35:
                return False
            zz = [geo.raster(np.array([p[0]]), np.array([p[1]]))[0] for p in pts]
            return max(abs(z) for z in zz) < 0.01
        for f in sorted((rd / "traj").glob("*.npz")):
            z = np.load(f)
            t, qpos, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
            ank = fk(qpos)
            st = steps_of(t, qpos, ank, stances_from_load(load), flat_ok)
            for s in st:
                s["fam"] = ttype
            allst += st
    return allst


def clips(pkl, fam):
    import joblib
    d = joblib.load(pkl); allst = []
    for k, c in d.items():
        if fam and c.get("family") != fam:
            continue
        fps = float(c["fps"]); T = len(c["dof"])
        rr = np.asarray(c["root_rot"])  # xyzw
        qpos = np.concatenate([np.asarray(c["root_trans_offset"]), rr[:, [3, 0, 1, 2]], np.asarray(c["dof"])], 1).astype(float)
        t = np.arange(T) / fps
        ank = fk(qpos)
        st = steps_of(t, qpos, ank, stances_from_kin(ank, fps))
        for s in st:
            s["clip"] = k; s["fam"] = c.get("family", "")
        allst += st
    return allst


if __name__ == "__main__":
    mode, src, out = sys.argv[1:4]
    extra = sys.argv[4] if len(sys.argv) > 4 else ""
    st = eval_routes(src, int(extra or 0)) if mode == "eval" else clips(src, extra)
    json.dump(st, open(out, "w"))
    print(out, len(st))
