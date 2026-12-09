#!/usr/bin/env python3
"""Waist depth camera pitch / roll calibration from a standing capture (2026-12-08). One command, desktop CPU, < 3 min.

    calib_waist.py --video <video/run_*/walk_t* dir> --blackbox <blackbox/run_* dir> [--t0 T --t1 T] [--current-pitch -2.0 --current-roll 0.0]
                   [--out FIG.png]

Inputs: the node's depth frames (depth_*.npz: d = 45 x 80 uint16 mm, t = node clock) and the blackbox imu.csv / joint_pos.csv (same clock).
Standing window: --t0/--t1, else the frames before the first WALK tick with vx > 0.1 (tick.csv, if present), restricted to frames whose
leg joints move < 0.01 rad over +-0.25 s (no tick.csv: every still frame of the capture, also between and after the steps).
Camera model: the ACP waist camera of the deploy core (deploy/acp/acp_deploy/core.cam_T, X2P_CAM_MOUNT=waist, 87 x 58 deg, 80 x 45),
IMU on the pelvis (--imu-on-pelvis, as the robot runs). Offsets are the node's --cam-pitch / --cam-roll (deg).
(a) Leg-mask IoU: the robot's visual meshes (x2_ultra.xml group 1), posed from joint_pos + IMU, ray-cast from the camera at each offset
    with a floor plane; mask = pixels < 0.85 m whose back-projected point is 2-15 cm above the floor (refitted at each offset from the
    pixels > 0.85 m); IoU real vs sim summed over 9 standing frames. Grid 1 deg, then 0.5 deg around the best.
(b) Floor plane: pixels > 0.85 m back-projected at each offset (40 standing frames), plane z = a x + b y + c; best = smallest tilt. Grid 0.5 deg.
Prints both bests, the agreement (within 1.5 deg on both axes), the scores at the current values and the NODE_ARGS fragment
(the mean of the two methods, rounded to 0.5 deg). Figure: real depth | masks at the current values | masks at the best.
"""
import argparse, glob, math, os, sys, time
import numpy as np

REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
os.environ["X2P_CAM_MOUNT"] = "waist"
sys.path.insert(0, REPO + "/deploy/acp")
from acp_deploy import core  # noqa: E402

ROBOT = os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")
W, H, HFOV, VFOV = 80, 45, 87.0, 58.0
T0 = time.time()


def log(msg):
    print("[%5.1f s] %s" % (time.time() - T0, msg), flush=True)


def read_csv(f, t0, t1):
    rows = []
    with open(f) as fh:
        h = fh.readline().strip().split(",")
        for line in fh:
            i = line.find(",")
            try:
                t = float(line[:i])
            except ValueError:
                continue
            if t < t0:
                continue
            if t > t1:
                break
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:
                continue
    return h, np.array(rows)


def R_of(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True, help="video/run_*/walk_t* folder with depth_*.npz")
    ap.add_argument("--blackbox", required=True, help="blackbox/run_* folder with imu.csv, joint_pos.csv (tick.csv optional)")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--current-pitch", type=float, default=-2.0)
    ap.add_argument("--current-roll", type=float, default=0.0)
    ap.add_argument("--out", default=None, help="figure path (default: <video dir>/../calib_waist_<walk dir>.png, else ~/acp_local)")
    a = ap.parse_args()

    # depth frames
    fr, ft = [], []
    for f in sorted(glob.glob(os.path.join(a.video, "depth_*.npz"))):
        z = np.load(f)
        fr.append(z["d"]); ft.append(z["t"])
    if not fr:
        sys.exit("no depth_*.npz in %s" % a.video)
    fr = np.concatenate(fr).astype(np.float32) / 1000.0; ft = np.concatenate(ft)
    log("depth: %d frames, t %.2f .. %.2f (%.1f s)" % (len(ft), ft[0], ft[-1], ft[-1] - ft[0]))

    # blackbox
    ih, I = read_csv(os.path.join(a.blackbox, "imu.csv"), ft[0] - 1, ft[-1] + 1)
    jh, J = read_csv(os.path.join(a.blackbox, "joint_pos.csv"), ft[0] - 1, ft[-1] + 1)
    if len(I) == 0 or len(J) == 0:
        sys.exit("imu.csv / joint_pos.csv have no rows in the depth time range (clock mismatch?)")
    jh = jh[1:]; jt, JQ = J[:, 0], J[:, 1:]
    iw = [jh.index(n) for n in ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")]
    legs = [i for i, n in enumerate(jh) if any(k in n for k in ("hip", "knee", "ankle"))]
    log("blackbox: imu %d rows, joints %d rows" % (len(I), len(J)))

    # standing window
    t_end = ft[-1]
    tick = os.path.join(a.blackbox, "tick.csv")
    if a.t1 is not None:
        t_end = a.t1
    elif os.path.exists(tick):
        th, T = read_csv(tick, ft[0] - 1, ft[-1] + 1)
        if len(T):
            st_col = th.index("state")
            # state is text: re-read the two needed columns
            walk_t = None
            with open(tick) as fh:
                h = fh.readline().strip().split(",")
                ivx = h.index("vx")
                for line in fh:
                    c = line.strip().split(",")
                    try:
                        t = float(c[0])
                    except ValueError:
                        continue
                    if t < ft[0]:
                        continue
                    if c[st_col] == "WALK" and abs(float(c[ivx])) > 0.1:
                        walk_t = t
                        break
            if walk_t is not None:
                t_end = walk_t
    t_beg = a.t0 if a.t0 is not None else ft[0]

    def still(t):
        m = (jt > t - 0.25) & (jt < t + 0.25)
        return m.sum() > 5 and np.ptp(JQ[m][:, legs], 0).max() < 0.01

    cand = np.where((ft >= t_beg) & (ft <= t_end))[0]
    ok = np.array([still(ft[k]) for k in cand], bool)
    idx = cand[ok]
    if len(idx) < 10:
        sys.exit("only %d standing frames found; give --t0/--t1" % len(idx))
    log("standing: %d frames, t %.1f .. %.1f s after the first frame" % (len(idx), ft[idx[0]] - ft[0], ft[idx[-1]] - ft[0]))

    fx, fy = W / 2 / math.tan(math.radians(HFOV / 2)), H / 2 / math.tan(math.radians(VFOV / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    r = np.stack([np.ones_like(u), -(u - W / 2) / fx, -(v - H / 2) / fy], -1).reshape(-1, 3)   # point = z-depth * r

    def pose(k):
        i = np.argmin(np.abs(I[:, 0] - ft[k])); j = np.argmin(np.abs(jt - ft[k]))
        return R_of(I[i, 1:5]), JQ[j, iw], j

    # (b) floor plane
    selb = idx[:: max(1, len(idx) // 40)]
    poses = [pose(k) for k in selb]

    def floor_fit(p, ro):
        A_, B_ = [], []
        for (Rp, qw, _), k in zip(poses, selb):
            c = core.cam_T(Rp, qw, p, ro); Rc, pc = c[:9].reshape(3, 3), c[9:]
            dz = fr[k].ravel(); m = dz > 0.85
            pts = (dz[m, None] * r[m]) @ Rc.T + pc
            A_.append(np.c_[pts[:, 0], pts[:, 1], np.ones(m.sum())]); B_.append(pts[:, 2])
        A_ = np.concatenate(A_); B_ = np.concatenate(B_)
        coef = np.linalg.lstsq(A_, B_, rcond=None)[0]
        return math.degrees(math.atan(math.hypot(coef[0], coef[1]))), coef, float(np.sqrt(np.mean((A_ @ coef - B_) ** 2)))

    fb = {}
    for p in np.arange(-6, 10.01, 0.5):
        for ro in np.arange(-4, 4.01, 0.5):
            fb[(round(p, 1), round(ro, 1))] = floor_fit(p, ro)
    bf = min(fb, key=lambda k: fb[k][0])
    cur = (round(a.current_pitch, 1), round(a.current_roll, 1))
    fc = fb.get(cur) or floor_fit(*cur)
    log("floor plane done (%d frames, %d offsets)" % (len(selb), len(fb)))

    # (a) leg masks
    import mujoco
    M = mujoco.MjModel.from_xml_path(ROBOT); D = mujoco.MjData(M)
    qadr = {M.joint(i).name: M.jnt_qposadr[i] for i in range(M.njnt)}
    gg = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    sela = selb[:: max(1, len(selb) // 8)]          # ~9 frames spread over the standing window (same as the floor fit)
    posed = []
    for k in sela:
        Rp, qw, j = pose(k)
        h = math.atan2(Rp[1, 0], Rp[0, 0]); ch, sh = math.cos(h), math.sin(h)
        Rhp = np.array([[ch, sh, 0], [-sh, ch, 0], [0, 0, 1]]) @ Rp
        q = np.zeros(4); mujoco.mju_mat2Quat(q, Rhp.ravel())
        qpos = np.zeros(M.nq); qpos[3:7] = q
        for n, val in zip(jh, JQ[j]):
            if n in qadr:
                qpos[qadr[n]] = val
        posed.append((k, Rp, qw, qpos))

    def masks_at(p, ro, keep=False):
        inter = union = 0; first = None
        for k, Rp, qw, qpos in posed:
            D.qpos[:] = qpos; mujoco.mj_kinematics(M, D)
            c = core.cam_T(Rp, qw, p, ro); Rc, pc = c[:9].reshape(3, 3), c[9:]
            dirs = r @ Rc.T; nrm = np.linalg.norm(dirs, axis=1); un = dirs / nrm[:, None]
            dist = np.full(len(un), -1.0); gid = np.zeros(len(un), np.int32)
            mujoco.mj_multiRay(M, D, pc.astype(float), un.ravel().astype(float), gg, 1, -1, gid, dist, None, len(un), 10.0)
            rz = fr[k].ravel(); far = rz > 0.85
            if far.sum() < 5:                                   # no floor seen beyond the legs: skip the frame
                continue
            fl = float(np.median(((rz[far, None] * r[far]) @ Rc.T + pc)[:, 2]))
            zr = np.where(dist > 0, dist / nrm, np.inf)
            tf = np.where(dirs[:, 2] < -1e-6, (fl - pc[2]) / dirs[:, 2], np.inf)
            sim = np.minimum(zr, tf); sim[~np.isfinite(sim)] = 0

            def mask(dz):
                hgt = ((dz[:, None] * r) @ Rc.T + pc)[:, 2] - fl
                return ((dz > 0) & (dz < 0.85) & (hgt > 0.02) & (hgt < 0.15)).reshape(H, W)
            ms, mr = mask(sim), mask(rz)
            inter += (ms & mr).sum(); union += (ms | mr).sum()
            if keep and first is None:
                first = (fr[k], mr, ms)
        return inter / max(union, 1), first

    iou = {}
    for p in np.arange(-6, 10.01, 1.0):
        for ro in np.arange(-4, 4.01, 1.0):
            iou[(round(p, 1), round(ro, 1))] = masks_at(p, ro)[0]
    b0 = max(iou, key=iou.get)
    for p in np.arange(b0[0] - 1, b0[0] + 1.01, 0.5):
        for ro in np.arange(b0[1] - 1, b0[1] + 1.01, 0.5):
            key = (round(p, 1), round(ro, 1))
            if key not in iou:
                iou[key] = masks_at(p, ro)[0]
    bi = max(iou, key=iou.get)
    ic = iou.get(cur)
    if ic is None:
        ic = masks_at(*cur)[0]
    log("leg masks done (%d frames, %d offsets)" % (len(posed), len(iou)))

    # report
    print()
    print("current (--cam-pitch %+.1f --cam-roll %+.1f): leg-mask IoU %.2f | floor tilt %.2f deg (slope x %+.3f, y %+.3f), rms %.1f cm"
          % (cur[0], cur[1], ic, fc[0], fc[1][0], fc[1][1], 100 * fc[2]))
    print("(a) leg-mask IoU best:  pitch %+.1f roll %+.1f  IoU %.2f" % (bi[0], bi[1], iou[bi]))
    print("(b) floor-plane best:   pitch %+.1f roll %+.1f  tilt %.2f deg, rms %.1f cm, floor %.3f m below the pelvis"
          % (bf[0], bf[1], fb[bf][0], 100 * fb[bf][2], -fb[bf][1][2]))
    agree = abs(bi[0] - bf[0]) <= 1.5 and abs(bi[1] - bf[1]) <= 1.5
    pf = round((bi[0] + bf[0]) / 2 * 2) / 2; rf = round((bi[1] + bf[1]) / 2 * 2) / 2
    print("agreement: %s (pitch %+.1f vs %+.1f, roll %+.1f vs %+.1f)" % ("OK" if agree else "NO - check the capture", bi[0], bf[0], bi[1], bf[1]))
    print("NODE_ARGS: --cam-pitch %.1f --cam-roll %.1f" % (pf, rf))

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, kc = masks_at(*cur, keep=True); _, kb = masks_at(*bi, keep=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].imshow(np.where(kc[0] > 0, kc[0], np.nan), cmap="viridis", vmin=0.2, vmax=2.5)
    ax[0].set_title("real depth (standing; white = invalid)", fontsize=9); ax[0].axis("off")
    for axx, kk, ttl in ((ax[1], kc, "current %+.1f / %+.1f: IoU %.2f, floor tilt %.1f deg" % (cur[0], cur[1], ic, fc[0])),
                         (ax[2], kb, "best %+.1f / %+.1f: IoU %.2f (floor fit %+.1f / %+.1f)" % (bi[0], bi[1], iou[bi], bf[0], bf[1]))):
        rgb = np.zeros((H, W, 3)); rgb[kk[1], 0] = 1; rgb[kk[2], 1] = 1
        axx.imshow(rgb); axx.set_title(ttl + "\nfeet / shin masks: real red, sim green, both yellow", fontsize=9); axx.axis("off")
    out = a.out or os.path.expanduser("~/acp_local/student_S/realdepth/calib_waist_%s.png" % os.path.basename(os.path.normpath(a.video)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    log("figure %s" % out)


if __name__ == "__main__":
    main()
