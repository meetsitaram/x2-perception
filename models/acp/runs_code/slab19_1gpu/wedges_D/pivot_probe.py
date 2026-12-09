"""slab19W pivot probe (2026-12-07, user's pivot-foot idea + correction "the foot that stays in place can still make small steps so it
doesn't skate"). What do the feet do now during commanded in-place turns on the NIST r3 eval (D 36,000 vs M_main 35,500)?

Turn bout = eval route driver command |yaw| > 0.2 rad/s and |v| < 0.15 m/s (as turn_rate.py / wedge_arcs.py), >= 10 frames, gaps <= 5
merged. Turn side = sign of the commanded yaw (left turn: left foot = inner = pivot). Per bout and foot, from FK of the 50 Hz qpos:
  sole centre (ankle_roll frame + (0.038, 0, -0.073)) and foot yaw;
  lifts / landings (analyze_D load hysteresis ON 40 N / OFF 10 N); landing distance from the foot's sole centre at the bout start
  (anchor); max travel from the anchor;
  skate while loaded (load > ON): sole-centre speed + 0.08 m x |yaw rate| (edge speed of a sole twisting about its centre);
  the ACP_PIVOT costs it would pay: land = sum over inner-foot landings clamp((d - D0) / (D1 - D0), 0, 1); skate = seconds x
  clamp((skate - S0) / S1, 0, 1), both feet.
    PY pivot_probe.py OUT.json RUN_DIR[,RUN_DIR...]   (RUN_DIR = eval/out/nist_v4_app_20261206/D36000 -> _fixed/_vary/_pad parts)
"""
import glob
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scorer_D"))
import analyze as A  # noqa: E402,F401
import analyze_D as AD  # noqa: E402

SC = np.array([0.038, 0.0, -0.073])
D0, D1, S0, S1, LEVER = 0.06, 0.16, 0.03, 0.10, 0.08
WEDGE = (3.65, 6.1, -0.05, 2.45)


def bouts(cmd):
    tr = (np.abs(cmd[:, 2]) > 0.2) & (np.linalg.norm(cmd[:, :2], axis=1) < 0.15)
    idx = np.nonzero(tr)[0]
    if len(idx) < 10:
        return []
    br = np.split(idx, np.nonzero(np.diff(idx) > 5)[0] + 1)
    return [(int(b[0]), int(b[-1])) for b in br if len(b) >= 10]


def one(args):
    f, ok_map = args
    import mujoco
    z = np.load(f)
    t, Q, load, cmd = z["t"], z["qpos"].astype(float), z["load"].astype(float), z["cmd"].astype(float)
    B = bouts(cmd)
    if not B:
        return []
    S = AD.scene(dict(family="nist", geom="nist"))
    m, d, feet = S["m"], S["d"], S["feet"]
    nq = min(m.nq, Q.shape[1])
    seed = int(pathlib.Path(f).stem)
    out = []
    for k0, k1 in B:
        k1 = min(k1 + 1, len(t) - 1)
        P, Y = [], []
        for k in range(k0, k1 + 1):
            q = Q[k, :nq].copy()
            q[3:7] /= np.linalg.norm(q[3:7])
            d.qpos[:nq] = q
            mujoco.mj_fwdPosition(m, d)
            pp, yy = [], []
            for i in range(2):
                R = d.xmat[feet[i]].reshape(3, 3)
                pp.append(d.xpos[feet[i]] + R @ SC)
                yy.append(np.arctan2(R[1, 0], R[0, 0]))
            P.append(pp); Y.append(yy)
        P, Y = np.array(P), np.unwrap(np.array(Y), axis=0)          # (T, 2, 3), (T, 2)
        L = load[k0:k1 + 1]
        dt = 0.02
        side = 0 if np.median(cmd[k0:k1 + 1, 2]) > 0 else 1         # left turn -> left (0) inner
        x, y = Q[k0, 0], Q[k0, 1]
        where = "wedge" if (WEDGE[0] < x < WEDGE[1] and WEDGE[2] < y < WEDGE[3]) else "flat"
        yaw_pel = abs(np.unwrap(np.array([np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)) for q in Q[k0:k1 + 1]]))[-1:] -
                      np.unwrap(np.array([np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)) for q in Q[k0:k1 + 1]]))[:1])[0]
        rec = dict(f=f, seed=seed, k0=k0, T=(k1 - k0) * dt, where=where, side=side, yaw=float(yaw_pel), ok=ok_map.get((f.split("/part_")[0], seed)),
                   pel=float(np.linalg.norm(Q[k1, :2] - Q[k0, :2])))
        for role, i in (("inner", side), ("outer", 1 - side)):
            on = L[:, i] > AD.ON
            st = on[0]
            lands, lifts = [], 0
            for k in range(1, len(L)):
                if st and L[k, i] < AD.OFF:
                    st = False; lifts += 1
                elif not st and L[k, i] > AD.ON:
                    st = True
                    k2 = min(k + 5, len(L) - 1)                     # settled landing (0.1 s)
                    lands.append(float(np.linalg.norm(P[k2, i, :2] - P[0, i, :2])))
            v = np.linalg.norm(np.diff(P[:, i, :2], axis=0), axis=1) / dt
            wz = np.abs(np.diff(Y[:, i])) / dt
            ld = on[1:] & on[:-1]
            sk = v + LEVER * wz
            skc = np.clip((sk - S0) / S1, 0, 1) * ld
            rec[role] = dict(lifts=lifts, lands=lands, travel=float(np.linalg.norm(P[:, i, :2] - P[0, i, :2], axis=1).max()),
                             land_cost=float(sum(np.clip((np.array(lands) - D0) / (D1 - D0), 0, 1))) if lands else 0.0,
                             yaw_total=float(abs(Y[-1, i] - Y[0, i])), yaw_loaded=float((np.abs(np.diff(Y[:, i])) * ld).sum()),
                             slip_loaded=float((np.linalg.norm(np.diff(P[:, i, :2], axis=0), axis=1) * ld).sum()),
                             skate_s=float(skc.sum() * dt), loaded_s=float(ld.sum() * dt),
                             skate_p50=float(np.median(sk[ld])) if ld.any() else 0.0)
        out.append(rec)
    return out


def main():
    dst = sys.argv[1]
    jobs = []
    for run in sys.argv[2].split(","):
        for mode in ("fixed", "vary", "pad"):
            for part in sorted(glob.glob("%s_%s/part_*" % (run, mode))):
                okm = {}
                try:
                    for r in json.load(open(part + "/results.json")):
                        okm[(part.split("/part_")[0], int(r["seed"]))] = bool(r["success"])
                except Exception:
                    pass
                for f in sorted(glob.glob(part + "/traj/*.npz")):
                    jobs.append((f, okm))
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as p:
        res = [r for rr in p.imap_unordered(one, jobs, chunksize=2) for r in rr]
    json.dump(res, open(dst, "w"))
    print("bouts", len(res))


if __name__ == "__main__":
    main()
