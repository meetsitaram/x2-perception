"""Side-by-side metrics of two real-robot runs from an.py timelines + black box (imu, tick).
usage: cmp.py name1 timeline1.npz blackbox1 name2 timeline2.npz blackbox2
Per 4x4 approach (clusters of beam_x <= 0.1 m while walking): pelvis-to-face distance at the first lift > 8 cm,
max swing apex 3 s before / after first beam_x <= 0 ("contact"), time and pelvis advance with the beam <= 0.1 m ahead (push),
torso tilt peak after contact and time to settle (< 10 deg for 0.5 s).
Overall: pelvis speed on the flat (walk stick on, straight, no beam within 0.3 m), foot advance and
apex per swing on the flat, yaw rate during turn-stick (|wz| > 0.5), stall share (walk stick on, speed < 0.05 m/s)."""
import sys, numpy as np, pandas as pd
SET = 10.0   # deg, settle threshold (same for both runs)

def tilt_deg(imu):
    w, x, y, z = imu[["qw", "qx", "qy", "qz"]].values.T
    zz = 1 - 2 * (x * x + y * y)                     # body z-axis . world z
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))

def run(name, npz, bb):
    D = np.load(npz, allow_pickle=True); imu = pd.read_csv(bb + "/imu.csv").ffill(); tk = pd.read_csv(bb + "/tick.csv")
    t, qt, P, S, ST, YAW = D["t"], D["qt"], D["P"], D["S"], D["ST"], D["YAW"]
    walk_q = np.interp(qt, tk.t, (tk.state == "WALK").astype(float)) > 0.5
    stick = np.interp(qt, tk.t, (tk.vx > 0.05).astype(float)) > 0.5
    wz = np.interp(qt, tk.t, tk.wz)
    k = 25; px = np.convolve(P[:, 0], np.ones(k) / k, "same"); py = np.convolve(P[:, 1], np.ones(k) / k, "same")
    sp = np.hypot(np.gradient(px, qt), np.gradient(py, qt))
    yr = np.gradient(np.unwrap(YAW), qt); yr = np.convolve(yr, np.ones(k) / k, "same")
    bx = np.interp(qt, t, np.nan_to_num(D["beam_x"], nan=9.0)); hm = np.interp(qt, t, D["hmax_ahead"])
    til = np.interp(qt, imu.t, tilt_deg(imu))
    dz = S[:, :, 2] - S[np.arange(len(qt)), ST, 2][:, None]
    # swings: per foot, runs where it is not the stance foot
    sw = []
    for f in (0, 1):
        m = ST != f; i = 0
        while i < len(qt):
            if m[i]:
                j = i
                while j < len(qt) and m[j]: j += 1
                if qt[j - 1] - qt[i] >= 0.15:
                    h = YAW[i]; d = S[j - 1, f, :2] - S[i, f, :2]
                    sw.append((qt[i], qt[j - 1], f, dz[i:j, f].max(), d[0] * np.cos(h) + d[1] * np.sin(h)))
                i = j
            else: i += 1
    sw = np.array(sorted(sw))
    flat = walk_q & stick & (abs(wz) < 0.05) & (bx > 0.3)
    # flat swings: whole swing inside flat time
    fs = np.array([s for s in sw if flat[np.searchsorted(qt, s[0]):np.searchsorted(qt, s[1]) + 1].mean() > 0.8])
    p90 = np.percentile(til[flat], 90) if flat.any() else 3.0
    turn = walk_q & (abs(wz) > 0.5)
    # lifts: per foot, runs with the sole > 1 cm above the stance sole for >= 0.1 s (catches the tiny steps the stance switch misses)
    lf = []
    for f in (0, 1):
        m = dz[:, f] > 0.01; i = 0
        while i < len(qt):
            if m[i]:
                j = i
                while j < len(qt) and m[j]: j += 1
                if qt[j - 1] - qt[i] >= 0.1 and (flat & (sp > 0.1))[i:j].mean() > 0.8:
                    h = YAW[i]; d = S[j - 1, f, :2] - S[i, f, :2]; lf.append((dz[i:j, f].max(), d[0] * np.cos(h) + d[1] * np.sin(h)))
                i = j
            else: i += 1
    lf = np.array(lf); fl_s = np.sum(np.diff(qt)[(flat & (sp > 0.1))[:-1]])
    out = dict(name=name, moving_s=fl_s, lifts_per_s=len(lf) / fl_s, lift_h=np.median(lf[:, 0]), lift_adv=np.median(lf[:, 1]), lift_adv90=np.percentile(lf[:, 1], 90),
               moving_v=np.median(sp[flat & (sp > 0.05)]),
               turn_tilt_p95=np.percentile(til[turn], 95), turn_tilt_gt15_s=np.sum(np.diff(qt)[(turn & (til > 15))[:-1]]), flat_s=flat.sum() / 100 if False else np.sum(np.diff(qt)[flat[:-1]]),
               flat_v=np.median(sp[flat]), flat_v90=np.percentile(sp[flat], 90),
               walk_stall=np.mean(sp[walk_q & stick] < 0.05), walk_v=np.median(sp[walk_q & stick]),
               near_stall=np.mean(sp[walk_q & stick & (bx > 0.25) & (bx < 0.65)] < 0.05) if (walk_q & stick & (bx > 0.25) & (bx < 0.65)).any() else np.nan,
               near_s=np.sum(np.diff(qt)[(walk_q & stick & (bx > 0.25) & (bx < 0.65))[:-1]]),
               n_fs=len(fs), fs_len=np.median(fs[:, 4]) if len(fs) else np.nan, fs_h=np.median(fs[:, 3]) if len(fs) else np.nan,
               fs_h90=np.percentile(fs[:, 3], 90) if len(fs) else np.nan,
               cad=len(fs) / max(np.sum(np.diff(qt)[flat[:-1]]), 1e-3),
               turn_s=np.sum(np.diff(qt)[turn[:-1]]), turn_rate=np.median(abs(yr[turn])), turn_rate90=np.percentile(abs(yr[turn]), 90),
               turn_inplace=np.median(abs(yr[turn & ~stick])) if (turn & ~stick).any() else np.nan,
               turn_walk=np.median(abs(yr[turn & stick])) if (turn & stick).any() else np.nan,
               tilt_p90_flat=p90, tilt_med_walk=np.median(til[walk_q & stick]))
    # approaches
    near = walk_q & (bx <= 0.1); idx = np.where(near)[0]; cl = []
    for i in idx:
        if cl and qt[i] - qt[cl[-1][1]] < 2.0: cl[-1][1] = i
        else: cl.append([i, i])
    ap = []
    for a, b in cl:
        if qt[b] - qt[a] < 0.1 or not stick[a:b + 1].any(): continue
        c = a + np.argmax(bx[a:b + 1] <= 0.0) if (bx[a:b + 1] <= 0.0).any() else a
        tc = qt[c]
        big = [s for s in sw if tc - 3 <= s[0] <= tc + 4 and s[3] > 0.08]
        if big:
            j = np.searchsorted(qt, big[0][0]); dist = np.median(bx[max(0, j - 30):j]); tl = big[0][0] - tc
        else: dist, tl = np.nan, np.nan
        pre = max([s[3] for s in sw if tc - 3 <= s[0] < tc] or [0]); post = max([s[3] for s in sw if tc <= s[0] <= tc + 3] or [0])
        push_s = np.sum(np.diff(qt[a:b + 1])[near[a:b]]); push_m = np.hypot(P[b, 0] - P[a, 0], P[b, 1] - P[a, 1])
        w = (qt >= tc) & (qt < tc + 3); pk = til[w].max(); ipk = np.where(w)[0][np.argmax(til[w])]
        ok = til[ipk:] < SET; st = np.nan
        for q in range(len(ok) - 50):
            if ok[q:q + 50].all(): st = qt[ipk + q] - qt[ipk]; break
        ap.append((tc, dist, tl, pre, post, push_s, push_m, pk, st, sum(1 for s in sw if qt[a] - 0.5 <= s[0] <= qt[b])))
    return out, ap

R = [run(*sys.argv[1 + 3 * i:4 + 3 * i]) for i in range(2)]
keys = list(R[0][0].keys())[1:]
print("%-14s" % "metric" + "".join("%14s" % r[0]["name"] for r in R))
for kk in keys: print("%-14s" % kk + "".join("%14.3f" % r[0][kk] for r in R))
for r in R:
    print("\n%s approaches: t_contact, pelvis->face at first lift>8cm (m), lift time rel contact (s), max swing pre / post (cm), "
          "time beam<=0.1 (s), pelvis advance then (m), tilt peak (deg), settle (s), swings" % r[0]["name"])
    for a in r[1]: print("  %6.1f  %5.2f %5.1f  %5.1f %5.1f  %4.1f %5.2f  %5.1f %5.2f  %d" % (a[0], a[1], a[2], 100 * a[3], 100 * a[4], a[5], a[6], a[7], a[8], a[9]))
