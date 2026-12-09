"""slab19SA: are the planner's footholds on the flight aligned? Per stairs_up / stairs_down episode (block stairs, axis +-x, start yaw
+-20 / 15 deg with the heading held): angle of the line through the planned footholds on the flight (lateral vs along-axis fit of the
targets' midpoints, x in [-0.3, 1.0]) vs the pelvis's mean yaw error there. python plan_axis.py BROAD TAG..."""
import glob, math, sys
import numpy as np
for tag in sys.argv[2:]:
    for fam, sg in (("stairs_up", 1.0), ("stairs_down", -1.0)):
        A, Y = [], []
        for f in sorted(glob.glob("%s/%s/fam/det/plan/%s__[0-9][0-9][0-9].npz" % (sys.argv[1], tag, fam))):
            p = np.load(f)["p"]; q = np.load(f.replace("/plan/", "/traj/"))["qpos"]
            P = p[p[:, :, 3] > 0.5] if p.shape[-1] == 4 else p.reshape(-1, p.shape[-1])
            P = P[(P[:, 0] > -0.3) & (P[:, 0] < 1.0)]
            P = np.unique(np.round(P[:, :2], 3), axis=0)
            m = (q[:, 0] > -0.3) & (q[:, 0] < 1.0)
            if len(P) < 3 or m.sum() < 10:
                continue
            a = math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0])) * sg
            w, x, y, z = q[m, 3], q[m, 4], q[m, 5], q[m, 6]
            yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            yaw = np.where(sg < 0, (yaw % 360) - 180, yaw)
            A.append(a); Y.append(float(np.mean(yaw)))
        A, Y = np.array(A), np.array(Y)
        if len(A):
            print("%s %s n %d: footholds line |angle| p50 %.1f p90 %.1f deg; pelvis |yaw| p50 %.1f p90 %.1f; corr(line, yaw) %.2f; slope line/yaw %.2f"
                  % (tag, fam, len(A), np.median(abs(A)), np.percentile(abs(A), 90), np.median(abs(Y)), np.percentile(abs(Y), 90),
                     np.corrcoef(A, Y)[0, 1], np.polyfit(Y, A, 1)[0]))
