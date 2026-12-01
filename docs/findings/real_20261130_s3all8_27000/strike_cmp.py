"""Real vs sim strike consequences. A strike = the swing foot (not stance) moving forward > 0.2 m/s stops (< 0.05 m/s along its
heading) while its sole is 1.5-10 cm above the stance sole and not coming down to land. Measures per event: stop time (s, until fw
speed > 0.15 again or it lands / lifts over), z rise during the stop (slid up?), pelvis fw speed before (mean -0.15..0) vs min in
0..0.5 s, torso tilt rise (peak in 0..0.8 s minus the mean -0.3..0)."""
import glob, os, sys
import numpy as np, pandas as pd, mujoco
MJCF = os.path.expanduser("~/Projects/sonic-final-cut/astra/worktrees/runtime/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")

def events(t, S, ST, YAW, tilt, dt):
    n = len(t); sw = 1 - ST
    idx = np.arange(n)
    Ssw = S[idx, sw]; Sst = S[idx, ST]
    rel = Ssw - Sst
    c, s = np.cos(YAW), np.sin(YAW)
    fwp = c * rel[:, 0] + s * rel[:, 1]
    h = max(1, int(round(0.04 / dt)))                     # 40 ms central difference
    v = np.full(n, np.nan); v[h:-h] = (fwp[2*h:] - fwp[:-2*h]) / (t[2*h:] - t[:-2*h])
    z = rel[:, 2]
    vz = np.full(n, np.nan); vz[h:-h] = (z[2*h:] - z[:-2*h]) / (t[2*h:] - t[:-2*h])
    # pelvis fw speed = - d/dt (stance sole relative to pelvis) ~ we use the swing-independent stance-anchored odometry: P given separately
    out = []; k = h + 1; seg_ok = lambda a, b: np.all(ST[a:b + 1] == ST[a])
    while k < n - h - 1:
        if v[k - 1] > 0.2 and v[k] <= 0.05 and 0.015 < z[k] < 0.10 and vz[k] > -0.15 and seg_ok(k - int(0.1/dt), k):
            j = k
            while j < n - h - 1 and v[j] < 0.15 and z[j] > 0.012 and z[j] < 0.12 and ST[j] == ST[k]:
                j += 1
            T = t[j] - t[k]
            zr = z[k:j + 1].max() - z[k]
            landed = z[j] <= 0.012
            out.append(dict(t=t[k], T=T, zrise=zr, z0=z[k], landed=landed, k=k, j=j))
            k = j + int(0.3 / dt)
        else:
            k += 1
    return out

def consequences(ev, t, P, YAW, tilt, dt):
    c, s = np.cos(YAW), np.sin(YAW)
    h = max(1, int(round(0.10 / dt)))                    # pelvis speed over 0.2 s (odometry anchor steps averaged out)
    pf = np.full(len(t), np.nan); dP = (P[2*h:] - P[:-2*h]) / (t[2*h:] - t[:-2*h])[:, None]
    pf[h:-h] = c[h:-h] * dP[:, 0] + s[h:-h] * dP[:, 1]
    for e in ev:
        k = e["k"]; a = lambda s_: k + int(round(s_ / dt))
        e["v0"] = np.nanmean(pf[a(-0.15):k]); e["vmin"] = np.nanmin(pf[k:a(0.5)])
        e["tilt0"] = np.mean(tilt[a(-0.3):k]); e["dtilt"] = np.max(tilt[k:a(0.8)]) - e["tilt0"]
    return ev

def real(npz, bb):
    D = np.load(npz, allow_pickle=True); t = D["qt"]; imu = pd.read_csv(bb + "/imu.csv").ffill()
    ii = np.clip(np.searchsorted(imu.t.values, t), 0, len(imu) - 1)
    tilt = np.degrees(np.arccos(np.clip(-imu.gz.values[ii] / np.linalg.norm(imu[["gx", "gy", "gz"]].values[ii], axis=1), -1, 1)))
    dt = float(np.median(np.diff(t)))
    ev = events(t, D["S"], D["ST"], D["YAW"], tilt, dt)
    bx = D["beam_x"]; tp = D["t"]
    for e in ev:
        i = np.searchsorted(tp, e["t"]); w = bx[max(0, i - 25):i + 5]
        e["face"] = bool(np.any((w > -0.15) & (w < 0.45)))           # a 4x4 strip in the planner map within 0.45 m ahead
    return consequences(ev, t, D["P"], D["YAW"], tilt, dt)

def sim(rec_dir):
    m = mujoco.MjModel.from_xml_path(MJCF); d = mujoco.MjData(m)
    feet = {sd: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == "%s_ankle_roll_link" % sd] for sd in ("left", "right")}
    torso = m.body("torso_link").id
    out = []
    for f in sorted(glob.glob(rec_dir + "/sim_record_*.npz")):
        z = np.load(f); q = z["qpos"]; t = z["t"]; st = 10                   # 10 ms sampling
        q = q[::st]; t = t[::st]; cf = z["c_face"][::st]
        n = len(t); S = np.zeros((n, 2, 3)); P = q[:, :3].copy(); YAW = np.zeros(n); tilt = np.zeros(n)
        for k in range(n):
            d.qpos[:] = q[k, :m.nq]; mujoco.mj_kinematics(m, d)
            for i, sd in enumerate(("left", "right")):
                pts = np.array([d.geom_xpos[g] - [0, 0, m.geom_rbound[g] * 0.3] for g in feet[sd]]); S[k, i] = pts[np.argmin(pts[:, 2])]
            R = d.xmat[1].reshape(3, 3); YAW[k] = np.arctan2(R[1, 0], R[0, 0])
            tilt[k] = np.degrees(np.arccos(np.clip(d.xmat[torso].reshape(3, 3)[2, 2], -1, 1)))
        ST = np.argmin(S[:, :, 2], axis=1)
        # sim heights are absolute: make them relative to the floor under the stance foot like the real odometry
        S[:, :, 2] -= S[np.arange(n), ST, 2][:, None]
        dt = 0.01
        ev = consequences(events(t, S, ST, YAW, tilt, dt), t, P, YAW, tilt, dt)
        for e in ev:
            e["face"] = bool(cf[max(0, e["k"] - 5):e["k"] + 5].any()); e["file"] = os.path.basename(f)
        out += ev
    return out

def summ(name, ev):
    if not ev:
        print(name, "no events"); return
    a = lambda k: np.array([e[k] for e in ev], float)
    T, zr, dv, dtl = a("T"), a("zrise"), a("v0") - a("vmin"), a("dtilt")
    q = lambda x: "%.2f / %.2f / %.2f" % tuple(np.nanpercentile(x, [25, 50, 90]))
    print("%-26s n %2d | stop s p25/50/90 %s | slid up >2cm %d | pelvis dv m/s %s | tilt rise deg %s | max tilt rise %.1f" % (
        name, len(ev), q(T), int((zr > 0.02).sum()), q(dv), q(dtl), np.nanmax(dtl)))

if __name__ == "__main__":
    S_ = sys.argv[1]
    allr = []
    for nm, npz, bb in (("real s4x4_25250", S_ + "/s4x4.npz", os.path.expanduser("~/x2_robot_logs/run_20261130_232400_s4x4_25250/blackbox")),
                        ("real s3all8_27000", S_ + "/s3all8.npz", os.path.expanduser("~/x2_robot_logs/run_20261130_2345_s3all8_27000/blackbox"))):
        ev = real(npz, bb); allr += ev; summ(nm, ev)
        for e in ev:
            print("   t %.2f near %d stop %.2f z0 %.3f zrise %.3f landed %d v0 %.2f vmin %.2f dtilt %.1f" % (e["t"], e["face"], e["T"], e["z0"], e["zrise"], e["landed"], e["v0"], e["vmin"], e["dtilt"]))
    summ("REAL all", allr); summ("REAL near a 4x4", [e for e in allr if e["face"]])
    B = sys.argv[2]
    alls = []
    for r in sorted(glob.glob(B + "/pert_*")):
        ev = sim(r); alls += ev; summ("sim " + os.path.basename(r), ev)
        for e in ev:
            print("   %s t %.2f face %d stop %.2f z0 %.3f zrise %.3f v0 %.2f vmin %.2f dtilt %.1f" % (e["file"], e["t"], e["face"], e["T"], e["z0"], e["zrise"], e["v0"], e["vmin"], e["dtilt"]))
    summ("SIM all", alls); summ("SIM face-contact only", [e for e in alls if e["face"]])
